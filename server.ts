import "dotenv/config";
import express, { type NextFunction, type Request, type Response } from "express";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";
import {
  cancelGeminiInteraction,
  streamGeminiInteraction,
  type AgentToolEvent,
} from "./server/gemini.ts";
import {
  closeJobSubscribers,
  createJob,
  deleteConversation,
  emitJobEvent,
  getArtifact,
  getJob,
  isValidUuid,
  listConversations,
  resolveConversationId,
  toJobSummary,
  upsertConversation,
  type ActiveJob,
  type ChatMessage,
  type MessagePart,
} from "./server/store.ts";

interface PersistedChatMessage extends ChatMessage {
  agent_events?: AgentToolEvent[];
}

interface HttpError extends Error {
  status?: number;
  statusCode?: number;
  type?: string;
}

const MODULE_DIR = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(MODULE_DIR, "dist");
const MAX_JSON_BYTES = 50 * 1024 * 1024;
const WORKER_PARSE_THRESHOLD = 256 * 1024;
const ABORT_SETTLE_TIMEOUT_MS = 8000;
const CANCEL_WAIT_TIMEOUT_MS = 2500;
const FINISHED_JOB_TTL_MS = 15 * 60 * 1000;
const MAX_RETAINED_FINISHED_JOBS = 50;

function parsePort(raw: string | undefined): number {
  if (!raw || !/^\d+$/.test(raw.trim())) return 3000;
  const parsed = Number.parseInt(raw.trim(), 10);
  if (parsed < 1 || parsed > 65535) return 3000;
  return parsed;
}

const PORT = parsePort(process.env.PORT);

const activeJobByConversation = new Map<string, ActiveJob>();
const deletedConversationTime = new Map<string, number>();
const jobCreatedAt = new Map<ActiveJob, number>();
const redirectQueues = new Map<ActiveJob, Array<string | MessagePart[]>>();
const latestJobStatus = new Map<ActiveJob, string>();
const subscriberCursors = new Map<Response, number>();
const pausedSubscribers = new WeakSet<Response>();
const finishedJobs: Array<{ job: ActiveJob; finishedAt: number }> = [];

function getErrorMessage(err: unknown, fallback = "Ismeretlen hiba történt."): string {
  if (err instanceof Error && err.message) return err.message;
  if (typeof err === "string" && err.trim()) return err;
  if (err && typeof err === "object" && "message" in err) {
    const msg = (err as { message?: unknown }).message;
    if (typeof msg === "string" && msg.trim()) return msg;
  }
  return fallback;
}

function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const record = err as { name?: unknown; code?: unknown };
  return record.name === "AbortError" || record.code === "ABORT_ERR";
}

function toWellFormedString(value: string): string {
  let out = "";
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = i + 1 < value.length ? value.charCodeAt(i + 1) : 0;
      if (next >= 0xdc00 && next <= 0xdfff) {
        out += value[i] + value[i + 1];
        i++;
      } else {
        out += "\ufffd";
      }
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      out += "\ufffd";
    } else {
      out += value[i];
    }
  }
  return out;
}

function encodeRfc5987(value: string): string {
  return encodeURIComponent(toWellFormedString(value)).replace(
    /['()*!]/g,
    (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`
  );
}

function buildContentDisposition(rawName: string): string {
  const safeName = toWellFormedString(rawName || "artifact").replace(/[\r\n]/g, " ").trim() || "artifact";
  const asciiFallback =
    safeName
      .replace(/[^\x20-\x7e]/g, "_")
      .replace(/["\\;]/g, "_")
      .trim() || "artifact";
  return `attachment; filename="${asciiFallback}"; filename*=UTF-8''${encodeRfc5987(safeName)}`;
}

function parseJsonInWorker(raw: string): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(
      'const { parentPort, workerData } = require("node:worker_threads"); parentPort.postMessage(JSON.parse(workerData));',
      { eval: true, workerData: raw }
    );
    let settled = false;
    worker.once("message", (parsed) => {
      settled = true;
      resolve(parsed);
    });
    worker.once("error", (err) => {
      settled = true;
      const parseErr = err as HttpError;
      parseErr.status = 400;
      reject(parseErr);
    });
    worker.once("exit", (code) => {
      if (!settled && code !== 0) {
        const exitErr = new Error("Érvénytelen JSON kérés.") as HttpError;
        exitErr.status = 400;
        reject(exitErr);
      }
    });
  });
}

async function parseJsonBodyMiddleware(req: Request, _res: Response, next: NextFunction): Promise<void> {
  const rawBody = req.body;
  if (!Buffer.isBuffer(rawBody)) {
    next();
    return;
  }
  if (rawBody.length === 0) {
    req.body = {};
    next();
    return;
  }
  try {
    const text = rawBody.toString("utf8");
    req.body = rawBody.length > WORKER_PARSE_THRESHOLD ? await parseJsonInWorker(text) : JSON.parse(text);
    next();
  } catch (err) {
    const httpErr = new Error(getErrorMessage(err, "Érvénytelen JSON formátum.")) as HttpError;
    httpErr.status = 400;
    next(httpErr);
  }
}

function isValidMessagePart(part: unknown): part is MessagePart {
  if (!part || typeof part !== "object" || Array.isArray(part)) return false;
  const record = part as Record<string, unknown>;
  if (record.type === "text") {
    return typeof record.text === "string" && record.text.trim().length > 0;
  }
  if (record.type === "image_url") {
    const imageUrl = record.image_url;
    if (!imageUrl || typeof imageUrl !== "object" || Array.isArray(imageUrl)) return false;
    return typeof (imageUrl as { url?: unknown }).url === "string" && (imageUrl as { url: string }).url.trim().length > 0;
  }
  return typeof record.type === "string" && record.type.length > 0;
}

function isValidMessageContent(content: unknown): content is string | MessagePart[] {
  if (typeof content === "string") return content.trim().length > 0;
  if (Array.isArray(content) && content.length > 0) {
    return content.some((part) => isValidMessagePart(part)) && content.every((part) => part !== null && typeof part === "object");
  }
  return false;
}

function validateChatMessages(raw: unknown): raw is ChatMessage[] {
  if (!Array.isArray(raw) || raw.length === 0) return false;
  for (const item of raw) {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const msg = item as Record<string, unknown>;
    if (msg.role !== "user" && msg.role !== "assistant" && msg.role !== "system") return false;
    if (typeof msg.content === "string") {
      if (!msg.content && msg.role === "user") return false;
    } else if (Array.isArray(msg.content)) {
      if (!msg.content.length && msg.role === "user") return false;
      if (!msg.content.every((part) => part !== null && typeof part === "object")) return false;
    } else {
      return false;
    }
  }
  return true;
}

function mergeUserContent(
  first: string | MessagePart[],
  second: string | MessagePart[]
): string | MessagePart[] {
  if (typeof first === "string" && typeof second === "string") {
    return `${first}\n\n${second}`;
  }
  const toParts = (value: string | MessagePart[]): MessagePart[] =>
    typeof value === "string" ? [{ type: "text", text: value }] : value.slice();
  return [...toParts(first), ...toParts(second)];
}

function appendUserMessageToModelContext(messages: ChatMessage[], content: string | MessagePart[]): void {
  const last = messages[messages.length - 1];
  if (last && last.role === "user") {
    last.content = mergeUserContent(last.content, content);
    return;
  }
  messages.push({ role: "user", content });
}

function buildAssistantMessage(
  content: string,
  reasoning: string,
  agentEvents: AgentToolEvent[]
): PersistedChatMessage | null {
  if (!content) return null;
  const msg: PersistedChatMessage = {
    role: "assistant",
    content,
  };
  if (reasoning) msg.reasoning_content = reasoning;
  if (agentEvents.length) msg.agent_events = agentEvents.slice();
  return msg;
}

function canWriteToSubscriber(res: Response): boolean {
  return !res.writableEnded && !res.destroyed && !pausedSubscribers.has(res);
}

function writeChunkWithBackpressure(res: Response, chunk: string): void {
  if (res.writableEnded || res.destroyed) return;
  try {
    const ok = res.write(chunk);
    if (!ok && !pausedSubscribers.has(res)) {
      pausedSubscribers.add(res);
      res.once("drain", () => {
        pausedSubscribers.delete(res);
      });
    }
  } catch {
    pausedSubscribers.add(res);
  }
}

function waitForDrain(res: Response): Promise<void> {
  if (res.writableEnded || res.destroyed) return Promise.resolve();
  return new Promise((resolve) => {
    const cleanup = () => {
      res.off("drain", onDone);
      res.off("close", onDone);
      res.off("error", onDone);
    };
    const onDone = () => {
      cleanup();
      resolve();
    };
    res.once("drain", onDone);
    res.once("close", onDone);
    res.once("error", onDone);
  });
}

function writeLiveStatus(job: ActiveJob, label: string): void {
  latestJobStatus.set(job, label);
  if (!job.subscribers.size) return;
  const frame = `data: ${JSON.stringify({ type: "status", label })}\n\n`;
  for (const res of job.subscribers) {
    if (canWriteToSubscriber(res)) {
      writeChunkWithBackpressure(res, frame);
    }
  }
}

function initSseHeaders(res: Response, statusCode = 200): void {
  res.status(statusCode);
  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders();
}

function subscribeToJob(req: Request, res: Response, job: ActiveJob, minEventId = 0): boolean {
  if (res.writableEnded || res.destroyed || req.destroyed) return false;
  subscriberCursors.set(res, minEventId);
  job.subscribers.add(res);
  const detach = () => {
    job.subscribers.delete(res);
    subscriberCursors.delete(res);
  };
  res.once("close", detach);
  req.once("aborted", detach);
  return true;
}

function emitOrderedJobEvent(job: ActiveJob, data: Record<string, unknown>): void {
  const skipped = new Set<Response>();
  const nextId = job.events.length + 1;
  for (const res of job.subscribers) {
    const minCursor = subscriberCursors.get(res) ?? 0;
    if (nextId <= minCursor || !canWriteToSubscriber(res)) {
      skipped.add(res);
      job.subscribers.delete(res);
    }
  }
  try {
    emitJobEvent(job, data);
  } finally {
    for (const res of skipped) {
      if (!res.writableEnded && !res.destroyed) {
        job.subscribers.add(res);
      }
    }
  }
}

async function safeCancelGeminiInteraction(interactionId?: string): Promise<void> {
  if (!interactionId) return;
  try {
    await Promise.race([
      cancelGeminiInteraction(interactionId),
      new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, CANCEL_WAIT_TIMEOUT_MS);
        timer.unref();
      }),
    ]);
  } catch {
  }
}

async function abortActiveTurn(job: ActiveJob): Promise<void> {
  const interactionId = job.interactionId;
  job.abortController.abort();
  await safeCancelGeminiInteraction(interactionId);
}

function isJobDeleted(job: ActiveJob): boolean {
  const deletedAt = deletedConversationTime.get(job.conversation_id);
  const created = jobCreatedAt.get(job) ?? 0;
  return deletedAt !== undefined && created <= deletedAt;
}

function persistJobConversation(job: ActiveJob, messages: ChatMessage[]): void {
  job.messagesSnapshot = messages.slice();
  if (isJobDeleted(job)) return;
  upsertConversation(job.conversation_id, job.messagesSnapshot, toJobSummary(job));
}

function pruneFinishedJobs(): void {
  const now = Date.now();
  while (finishedJobs.length > MAX_RETAINED_FINISHED_JOBS) {
    const oldest = finishedJobs.shift();
    if (!oldest) break;
    oldest.job.events.length = 0;
    oldest.job.messagesSnapshot.length = 0;
    oldest.job.response_content = "";
    oldest.job.response_reasoning = "";
    latestJobStatus.delete(oldest.job);
    redirectQueues.delete(oldest.job);
    jobCreatedAt.delete(oldest.job);
  }
  while (finishedJobs.length && now - finishedJobs[0].finishedAt > FINISHED_JOB_TTL_MS) {
    const expired = finishedJobs.shift();
    if (!expired) break;
    expired.job.events.length = 0;
    expired.job.messagesSnapshot.length = 0;
    expired.job.response_content = "";
    expired.job.response_reasoning = "";
    latestJobStatus.delete(expired.job);
    redirectQueues.delete(expired.job);
    jobCreatedAt.delete(expired.job);
  }
}

const cleanupTimer = setInterval(pruneFinishedJobs, 60 * 1000);
cleanupTimer.unref();

function raceStreamWithAbortWatchdog(
  promise: Promise<void>,
  signal: AbortSignal
): Promise<void> {
  if (signal.aborted) {
    const abortErr = new Error("A művelet megszakítva.");
    abortErr.name = "AbortError";
    return Promise.reject(abortErr);
  }
  return new Promise<void>((resolve, reject) => {
    let watchdog: ReturnType<typeof setTimeout> | null = null;
    const cleanup = () => {
      signal.removeEventListener("abort", onAbort);
      if (watchdog) {
        clearTimeout(watchdog);
        watchdog = null;
      }
    };
    const onAbort = () => {
      if (watchdog) return;
      watchdog = setTimeout(() => {
        cleanup();
        const abortErr = new Error("A művelet megszakítva.");
        abortErr.name = "AbortError";
        reject(abortErr);
      }, ABORT_SETTLE_TIMEOUT_MS);
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      () => {
        cleanup();
        resolve();
      },
      (err) => {
        cleanup();
        reject(err);
      }
    );
  });
}

function parseStrictNonNegativeInt(raw: string): number | null {
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const parsed = Number.parseInt(trimmed, 10);
  return Number.isSafeInteger(parsed) ? parsed : null;
}

function extractEventCursor(req: Request): { ok: true; cursor: number } | { ok: false } {
  let cursor = 0;
  if (req.query.after !== undefined) {
    if (typeof req.query.after !== "string") return { ok: false };
    const parsedQuery = parseStrictNonNegativeInt(req.query.after);
    if (parsedQuery === null) return { ok: false };
    cursor = parsedQuery;
  }
  const lastEventIdHeader = req.header("last-event-id");
  if (lastEventIdHeader !== undefined) {
    const parsedHeader = parseStrictNonNegativeInt(lastEventIdHeader);
    if (parsedHeader === null) return { ok: false };
    cursor = Math.max(cursor, parsedHeader);
  }
  return { ok: true, cursor };
}

function formatStatusLabel(phase: string, elapsedSec: number, rawLabel?: string): string {
  const cleanPhase = phase.replace(/…$/, "");
  if (elapsedSec <= 0) return rawLabel || `${cleanPhase}…`;
  return `${cleanPhase} · ${elapsedSec} mp`;
}

async function runChatJob(job: ActiveJob): Promise<void> {
  const workingMessages: ChatMessage[] = job.messagesSnapshot.slice();
  let turnStartedAt = Date.now();
  let lastStatusPhase = "Mély gondolkodás folyamatban";
  let lastElapsedSec = -1;
  let turnAgentEvents: AgentToolEvent[] = [];

  const heartbeat = setInterval(() => {
    try {
      if (job.status !== "running" || !job.subscribers.size) return;
      if (!job.response_content) {
        const elapsedSec = Math.floor((Date.now() - turnStartedAt) / 1000);
        if (elapsedSec > 0 && elapsedSec !== lastElapsedSec) {
          lastElapsedSec = elapsedSec;
          writeLiveStatus(job, formatStatusLabel(lastStatusPhase, elapsedSec));
          return;
        }
      }
      for (const res of job.subscribers) {
        if (canWriteToSubscriber(res)) {
          writeChunkWithBackpressure(res, ": ping\n\n");
        }
      }
    } catch {
    }
  }, 2000);

  let terminalStatus: "completed" | "cancelled" | "failed" = "completed";
  let terminalError: string | undefined;

  try {
    while (true) {
      const turnController = new AbortController();
      job.abortController = turnController;
      job.interactionId = undefined;
      job.response_content = "";
      job.response_reasoning = "";
      turnAgentEvents = [];
      turnStartedAt = Date.now();
      lastStatusPhase = "Mély gondolkodás folyamatban";
      lastElapsedSec = -1;

      const isTurnInactive = () =>
        turnController.signal.aborted || job.stoppedByUser || isJobDeleted(job);

      let turnAbortedForRedirect = false;

      try {
        await raceStreamWithAbortWatchdog(
          streamGeminiInteraction(
            workingMessages,
            {
              onInteractionCreated: (interactionId) => {
                if (isTurnInactive()) {
                  void safeCancelGeminiInteraction(interactionId);
                  return;
                }
                job.interactionId = interactionId;
              },
              onStatus: (label) => {
                if (isTurnInactive()) return;
                lastStatusPhase = label.replace(/…$/, "");
                const elapsedSec = Math.floor((Date.now() - turnStartedAt) / 1000);
                if (elapsedSec > lastElapsedSec) {
                  lastElapsedSec = elapsedSec;
                }
                writeLiveStatus(job, formatStatusLabel(lastStatusPhase, elapsedSec, label));
              },
              onTextDelta: (text) => {
                if (isTurnInactive()) return;
                job.response_content += text;
                emitOrderedJobEvent(job, { type: "delta", content: text });
              },
              onThoughtDelta: (text) => {
                if (isTurnInactive()) return;
                job.response_reasoning += text;
                emitOrderedJobEvent(job, { type: "delta", reasoning_content: text });
              },
              onAgentEvent: (event) => {
                if (isTurnInactive()) return;
                turnAgentEvents.push(event);
                emitOrderedJobEvent(job, { type: "agent_event", event });
              },
            },
            turnController.signal
          ),
          turnController.signal
        );
      } catch (err) {
        const queuedRedirects = redirectQueues.get(job);
        if (
          isAbortError(err) &&
          turnController.signal.aborted &&
          !job.stoppedByUser &&
          !isJobDeleted(job) &&
          queuedRedirects &&
          queuedRedirects.length > 0
        ) {
          turnAbortedForRedirect = true;
        } else {
          throw err;
        }
      }

      const queuedRedirects = redirectQueues.get(job);
      if (
        !job.stoppedByUser &&
        !isJobDeleted(job) &&
        queuedRedirects &&
        queuedRedirects.length > 0
      ) {
        const nextRedirect = queuedRedirects.shift()!;
        const partialMsg = buildAssistantMessage(
          job.response_content,
          job.response_reasoning,
          turnAgentEvents
        );
        const updatedSnapshot = job.messagesSnapshot.slice();
        if (partialMsg) {
          updatedSnapshot.push(partialMsg);
          workingMessages.push(partialMsg);
        }
        updatedSnapshot.push({ role: "user", content: nextRedirect });
        appendUserMessageToModelContext(workingMessages, nextRedirect);
        persistJobConversation(job, updatedSnapshot);
        emitOrderedJobEvent(job, {
          type: "turn_reset",
          redirect_message: nextRedirect,
        });
        continue;
      }

      if (turnAbortedForRedirect) {
        const abortErr = new Error("A művelet megszakítva.");
        abortErr.name = "AbortError";
        throw abortErr;
      }

      if (!job.response_content && !job.response_reasoning && !job.stoppedByUser) {
        throw new Error("A modell üres választ adott vissza.");
      }

      terminalStatus = "completed";
      break;
    }
  } catch (err) {
    if (job.stoppedByUser && isAbortError(err)) {
      terminalStatus = "cancelled";
    } else if (isJobDeleted(job)) {
      terminalStatus = "cancelled";
    } else {
      terminalStatus = "failed";
      terminalError = getErrorMessage(err, "Ismeretlen hiba történt.");
    }
  } finally {
    clearInterval(heartbeat);
  }

  try {
    job.status = terminalStatus;
    if (terminalError) {
      job.error = terminalError;
    }
    const finalMessages = job.messagesSnapshot.slice();
    const assistantMsg = buildAssistantMessage(
      job.response_content,
      job.response_reasoning,
      turnAgentEvents
    );
    if (assistantMsg) {
      finalMessages.push(assistantMsg);
    }
    persistJobConversation(job, finalMessages);

    if (terminalStatus === "failed") {
      emitOrderedJobEvent(job, { type: "error", message: terminalError || "Ismeretlen hiba történt." });
    } else {
      emitOrderedJobEvent(job, { type: "done", status: terminalStatus });
    }
  } catch {
  } finally {
    if (activeJobByConversation.get(job.conversation_id) === job) {
      activeJobByConversation.delete(job.conversation_id);
    }
    finishedJobs.push({ job, finishedAt: Date.now() });
    try {
      closeJobSubscribers(job);
    } catch {
    }
  }
}

const app = express();

app.use(express.raw({ type: ["application/json", "application/*+json"], limit: MAX_JSON_BYTES }));
app.use(parseJsonBodyMiddleware);

app.get("/api/conversations", (_req, res) => {
  res.json({ conversations: listConversations() });
});

app.delete("/api/conversations/:id", async (req, res) => {
  const id = req.params.id;
  deletedConversationTime.set(id, Date.now());
  const runningJob = activeJobByConversation.get(id);
  if (runningJob && runningJob.status === "running") {
    runningJob.stoppedByUser = true;
    await abortActiveTurn(runningJob);
  }
  deleteConversation(id);
  res.json({ ok: true });
});

app.get("/api/artifacts/:id", (req, res) => {
  const artifact = getArtifact(req.params.id);
  if (!artifact) {
    res.status(404).json({ error: "A fájl nem található." });
    return;
  }
  res.setHeader("Content-Type", artifact.mimeType);
  res.setHeader("Content-Disposition", buildContentDisposition(artifact.name));
  res.setHeader("Content-Length", String(artifact.data.length));
  if (req.method === "HEAD") {
    res.end();
    return;
  }
  res.end(artifact.data);
});

app.post("/api/chat", (req, res) => {
  const body = req.body as {
    conversation_id?: string | null;
    messages?: unknown;
  };
  if (
    body?.conversation_id !== undefined &&
    body?.conversation_id !== null &&
    !isValidUuid(body.conversation_id)
  ) {
    res.status(400).json({ error: "Érvénytelen conversation_id." });
    return;
  }
  if (!validateChatMessages(body?.messages)) {
    res.status(400).json({ error: "Hiányzó vagy érvénytelen messages tömb." });
    return;
  }

  const messages = body.messages;
  const conversationId = resolveConversationId(body.conversation_id);
  if (activeJobByConversation.has(conversationId)) {
    res.status(409).json({ error: "Ebben a beszélgetésben már fut egy kérés." });
    return;
  }

  const job = createJob(conversationId, messages);
  jobCreatedAt.set(job, Date.now());
  redirectQueues.set(job, []);
  activeJobByConversation.set(conversationId, job);

  try {
    upsertConversation(conversationId, messages, toJobSummary(job));
    initSseHeaders(res, 200);
    subscribeToJob(req, res, job, 0);
    emitOrderedJobEvent(job, {
      type: "meta",
      conversation_id: conversationId,
      job_id: job.job_id,
    });
  } catch (err) {
    activeJobByConversation.delete(conversationId);
    job.status = "failed";
    job.error = getErrorMessage(err);
    finishedJobs.push({ job, finishedAt: Date.now() });
    if (!res.headersSent) {
      res.status(500).json({ error: job.error });
    } else if (!res.writableEnded) {
      res.end();
    }
    return;
  }

  void runChatJob(job).catch((err) => {
    job.status = "failed";
    job.error = getErrorMessage(err);
    if (activeJobByConversation.get(job.conversation_id) === job) {
      activeJobByConversation.delete(job.conversation_id);
    }
    try {
      closeJobSubscribers(job);
    } catch {
    }
  });
});

app.post("/api/chat/jobs/:jobId/stop", async (req, res) => {
  const job = getJob(req.params.jobId);
  if (!job) {
    res.status(404).json({ error: "A feladat nem található." });
    return;
  }
  if (job.status !== "running" || job.stoppedByUser) {
    res.status(409).json({ error: "A feladat már nem fut." });
    return;
  }
  job.stoppedByUser = true;
  await abortActiveTurn(job);
  res.json({ ok: true });
});

app.post("/api/chat/jobs/:jobId/redirect", async (req, res) => {
  const job = getJob(req.params.jobId);
  if (!job) {
    res.status(404).json({ error: "A feladat nem található." });
    return;
  }
  if (job.status !== "running" || job.stoppedByUser || isJobDeleted(job)) {
    res.status(409).json({ error: "A futó feladat már nem aktív." });
    return;
  }
  const message = (req.body as { message?: unknown })?.message;
  if (!isValidMessageContent(message)) {
    res.status(400).json({ error: "Hiányzó vagy érvénytelen üzenet." });
    return;
  }
  const queue = redirectQueues.get(job);
  if (queue) {
    queue.push(message);
  } else {
    redirectQueues.set(job, [message]);
  }
  await abortActiveTurn(job);
  res.json({ ok: true });
});

app.head("/api/chat/jobs/:jobId/events", (req, res) => {
  const job = getJob(req.params.jobId);
  if (!job) {
    initSseHeaders(res, 404);
    res.end();
    return;
  }
  const parsedCursor = extractEventCursor(req);
  if (!parsedCursor.ok) {
    initSseHeaders(res, 400);
    res.end();
    return;
  }
  initSseHeaders(res, 200);
  res.end();
});

app.get("/api/chat/jobs/:jobId/events", async (req, res) => {
  const job = getJob(req.params.jobId);
  if (!job) {
    initSseHeaders(res, 404);
    res.write(`data: ${JSON.stringify({ type: "error", message: "A feladat nem található." })}\n\n`);
    res.end();
    return;
  }
  const parsedCursor = extractEventCursor(req);
  if (!parsedCursor.ok) {
    initSseHeaders(res, 400);
    res.write(`data: ${JSON.stringify({ type: "error", message: "Érvénytelen after paraméter." })}\n\n`);
    res.end();
    return;
  }

  initSseHeaders(res, 200);

  let cursor = parsedCursor.cursor;
  let closed = false;
  const markClosed = () => {
    closed = true;
  };
  res.once("close", markClosed);
  req.once("aborted", markClosed);

  let index = Math.min(cursor, job.events.length);
  while (index > 0 && job.events[index - 1].id > cursor) {
    index--;
  }

  while (!closed) {
    if (index >= job.events.length) break;
    const batchEnd = Math.min(index + 64, job.events.length);
    for (; index < batchEnd && !closed; index++) {
      const ev = job.events[index];
      if (ev.id <= cursor) continue;
      cursor = ev.id;
      const chunk = `id: ${ev.id}\ndata: ${JSON.stringify(ev.data)}\n\n`;
      if (!res.writableEnded && !res.destroyed && !res.write(chunk)) {
        await waitForDrain(res);
      }
    }
    if (index < job.events.length && !closed) {
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
  }

  res.off("close", markClosed);
  req.off("aborted", markClosed);

  if (closed || res.writableEnded || res.destroyed) return;

  if (job.status !== "running") {
    if (job.events.length === 0) {
      const terminalPayload =
        job.status === "failed"
          ? { type: "error", message: job.error || "Ismeretlen hiba történt." }
          : { type: "done", status: job.status };
      res.write(`data: ${JSON.stringify(terminalPayload)}\n\n`);
    }
    res.end();
    return;
  }

  const subscribed = subscribeToJob(req, res, job, cursor);
  if (subscribed) {
    const currentStatus = latestJobStatus.get(job);
    if (currentStatus && !job.response_content && canWriteToSubscriber(res)) {
      writeChunkWithBackpressure(res, `data: ${JSON.stringify({ type: "status", label: currentStatus })}\n\n`);
    }
  }
});

app.use("/api", (_req, res) => {
  res.status(404).json({ error: "Az API végpont nem található." });
});

app.use((err: unknown, req: Request, res: Response, _next: NextFunction) => {
  if (res.headersSent) return;
  const httpErr = err as HttpError;
  let status = typeof httpErr?.status === "number" ? httpErr.status : typeof httpErr?.statusCode === "number" ? httpErr.statusCode : 500;
  let message = getErrorMessage(err, "Szerverhiba történt.");
  if (httpErr?.type === "entity.too.large") {
    status = 413;
    message = "A kérés mérete meghaladja az 50 MB-os korlátot.";
  } else if (httpErr?.type === "entity.parse.failed" || err instanceof SyntaxError) {
    status = 400;
    message = "Érvénytelen JSON kérés.";
  }
  res.status(status).json({ error: message });
});

function hasValidDistBuild(): boolean {
  try {
    if (!fs.existsSync(DIST_DIR) || !fs.statSync(DIST_DIR).isDirectory()) return false;
    const indexPath = path.join(DIST_DIR, "index.html");
    return fs.existsSync(indexPath) && fs.statSync(indexPath).isFile();
  } catch {
    return false;
  }
}

async function startServer(): Promise<void> {
  const httpServer = http.createServer(app);
  httpServer.requestTimeout = 0;
  httpServer.headersTimeout = 60000;
  httpServer.keepAliveTimeout = 65000;

  const isExplicitProduction = process.env.NODE_ENV === "production";
  const isExplicitDevelopment = process.env.NODE_ENV === "development";
  const validDist = hasValidDistBuild();

  if (isExplicitProduction || (!isExplicitDevelopment && validDist)) {
    if (!validDist) {
      throw new Error(`Hiányzik az éles build könyvtár vagy az index.html: ${DIST_DIR}`);
    }
    app.use(
      express.static(DIST_DIR, {
        maxAge: "1y",
        immutable: true,
        index: false,
        dotfiles: "ignore",
        setHeaders(res, filePath) {
          if (path.basename(filePath) === "index.html") {
            res.setHeader("Cache-Control", "no-cache");
          }
        },
      })
    );
    app.use((req, res, next) => {
      if (req.method !== "GET" && req.method !== "HEAD") {
        next();
        return;
      }
      if (
        req.path === "/assets" ||
        req.path.startsWith("/assets/") ||
        path.posix.extname(req.path)
      ) {
        res.status(404).end();
        return;
      }
      res.setHeader("Cache-Control", "no-cache");
      res.sendFile("index.html", { root: DIST_DIR, dotfiles: "allow" }, (err) => {
        if (err && !res.headersSent) {
          res.status(404).end();
        }
      });
    });
  } else {
    const { createServer } = await import("vite");
    const vite = await createServer({
      server: {
        middlewareMode: true,
        hmr: { server: httpServer },
      },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  await new Promise<void>((resolve, reject) => {
    const onError = (err: Error) => {
      httpServer.off("listening", onListening);
      reject(err);
    };
    const onListening = () => {
      httpServer.off("error", onError);
      console.log(`Server listening on http://0.0.0.0:${PORT}`);
      resolve();
    };
    httpServer.once("error", onError);
    httpServer.once("listening", onListening);
    httpServer.listen(PORT, "0.0.0.0");
  });
}

startServer().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
