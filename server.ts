import "dotenv/config";
import express from "express";
import fs from "node:fs";
import path from "node:path";
import { cancelGeminiInteraction, streamGeminiInteraction } from "./server/gemini.ts";
import {
  closeJobSubscribers,
  createJob,
  deleteConversation,
  emitJobEvent,
  getArtifact,
  getJob,
  listConversations,
  resolveConversationId,
  toJobSummary,
  upsertConversation,
  type ActiveJob,
  type ChatMessage,
  type MessagePart,
} from "./server/store.ts";

const app = express();
const PORT = 3000;
const DIST_DIR = path.resolve(process.cwd(), "dist");

app.use(express.json({ limit: "50mb" }));

app.get("/api/conversations", (_req, res) => {
  res.json({ conversations: listConversations() });
});

app.delete("/api/conversations/:id", (req, res) => {
  deleteConversation(req.params.id);
  res.json({ ok: true });
});

app.get("/api/artifacts/:id", (req, res) => {
  const artifact = getArtifact(req.params.id);
  if (!artifact) {
    res.status(404).json({ error: "A fájl nem található." });
    return;
  }
  res.setHeader("Content-Type", artifact.mimeType);
  res.setHeader("Content-Disposition", `attachment; filename="${encodeURIComponent(artifact.name)}"`);
  res.send(artifact.data);
});

async function runChatJob(job: ActiveJob): Promise<void> {
  const startedAt = Date.now();
  let lastStatusPhase = "Mély gondolkodás folyamatban";
  const heartbeat = setInterval(() => {
    if (job.status !== "running") return;
    for (const res of job.subscribers) {
      if (!res.writableEnded) {
        res.write(": ping\n\n");
      }
    }
    if (!job.response_content) {
      const elapsedSec = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
      emitJobEvent(job, {
        type: "status",
        label: `${lastStatusPhase} · ${elapsedSec} mp`,
      });
    }
  }, 2000);

  try {
    let workingMessages = job.messagesSnapshot.slice();

    while (true) {
      const turnController = new AbortController();
      job.abortController = turnController;
      job.redirectMessage = null;

      try {
        await streamGeminiInteraction(
          workingMessages,
          {
            onInteractionCreated: (interactionId) => {
              job.interactionId = interactionId;
            },
            onStatus: (label) => {
              lastStatusPhase = label.replace(/…$/, "");
              const elapsedSec = Math.max(0, Math.round((Date.now() - startedAt) / 1000));
              emitJobEvent(job, {
                type: "status",
                label: elapsedSec > 0 ? `${lastStatusPhase} · ${elapsedSec} mp` : label,
              });
            },
            onTextDelta: (text) => {
              job.response_content += text;
              emitJobEvent(job, { type: "delta", content: text });
            },
            onThoughtDelta: (text) => {
              job.response_reasoning += text;
              emitJobEvent(job, { type: "delta", reasoning_content: text });
            },
            onAgentEvent: (event) => {
              emitJobEvent(job, { type: "agent_event", event });
            },
          },
          turnController.signal
        );
      } catch (err) {
        if (job.redirectMessage && turnController.signal.aborted && !job.stoppedByUser) {
          const partial = job.response_content.trim();
          if (partial) {
            workingMessages.push({
              role: "assistant",
              content: partial,
              reasoning_content: job.response_reasoning || undefined,
            });
          }
          workingMessages.push({ role: "user", content: job.redirectMessage });
          job.messagesSnapshot = workingMessages.slice();
          continue;
        }
        throw err;
      }

      if (job.redirectMessage && !job.stoppedByUser) {
        const partial = job.response_content.trim();
        if (partial) {
          workingMessages.push({
            role: "assistant",
            content: partial,
            reasoning_content: job.response_reasoning || undefined,
          });
        }
        workingMessages.push({ role: "user", content: job.redirectMessage });
        job.messagesSnapshot = workingMessages.slice();
        continue;
      }

      break;
    }

    job.status = job.stoppedByUser ? "cancelled" : "completed";
    const finalMessages: ChatMessage[] = job.messagesSnapshot.slice();
    if (job.response_content || job.response_reasoning) {
      finalMessages.push({
        role: "assistant",
        content: job.response_content,
        thinking: job.response_reasoning || undefined,
        reasoning_content: job.response_reasoning || undefined,
      });
    }
    upsertConversation(job.conversation_id, finalMessages, toJobSummary(job));
    emitJobEvent(job, { type: "done" });
  } catch (err) {
    const isAbort = (err as { name?: string })?.name === "AbortError";
    if (job.stoppedByUser || isAbort) {
      job.status = "cancelled";
      const partialMessages: ChatMessage[] = job.messagesSnapshot.slice();
      if (job.response_content || job.response_reasoning) {
        partialMessages.push({
          role: "assistant",
          content: job.response_content,
          thinking: job.response_reasoning || undefined,
          reasoning_content: job.response_reasoning || undefined,
        });
      }
      upsertConversation(job.conversation_id, partialMessages, toJobSummary(job));
      emitJobEvent(job, { type: "done" });
    } else {
      const message = err instanceof Error ? err.message : "Ismeretlen hiba történt.";
      job.status = "failed";
      job.error = message;
      upsertConversation(job.conversation_id, job.messagesSnapshot, toJobSummary(job));
      emitJobEvent(job, { type: "error", message });
    }
  } finally {
    clearInterval(heartbeat);
    closeJobSubscribers(job);
  }
}

app.post("/api/chat", (req, res) => {
  const body = req.body as {
    conversation_id?: string | null;
    messages?: ChatMessage[];
  };
  const messages = Array.isArray(body?.messages) ? body.messages : [];
  const conversationId = resolveConversationId(body?.conversation_id);
  const job = createJob(conversationId, messages);

  upsertConversation(conversationId, messages, toJobSummary(job));

  res.status(200);
  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.setHeader("X-Chat-Job-Id", job.job_id);
  res.flushHeaders?.();

  job.subscribers.add(res);
  res.on("close", () => {
    job.subscribers.delete(res);
  });

  emitJobEvent(job, {
    type: "meta",
    conversation_id: conversationId,
    job_id: job.job_id,
  });

  void runChatJob(job);
});

app.post("/api/chat/jobs/:jobId/stop", (req, res) => {
  const job = getJob(req.params.jobId);
  if (!job) {
    res.json({ ok: true });
    return;
  }
  job.stoppedByUser = true;
  job.abortController.abort();
  void cancelGeminiInteraction(job.interactionId);
  res.json({ ok: true });
});

app.post("/api/chat/jobs/:jobId/redirect", (req, res) => {
  const job = getJob(req.params.jobId);
  if (!job || job.status !== "running") {
    res.status(404).json({ error: "A futó feladat már nem aktív." });
    return;
  }
  const message = (req.body as { message?: string | MessagePart[] })?.message;
  if (!message) {
    res.status(400).json({ error: "Hiányzó üzenet." });
    return;
  }
  job.redirectMessage = message;
  job.abortController.abort();
  void cancelGeminiInteraction(job.interactionId);
  res.json({ ok: true });
});

app.get("/api/chat/jobs/:jobId/events", (req, res) => {
  const job = getJob(req.params.jobId);
  if (!job) {
    res.status(404).json({ error: "A feladat nem található." });
    return;
  }
  const after = Number.parseInt(String(req.query.after || "0"), 10) || 0;

  res.status(200);
  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders?.();

  for (const ev of job.events) {
    if (ev.id > after) {
      res.write(`id: ${ev.id}\ndata: ${JSON.stringify(ev.data)}\n\n`);
    }
  }

  if (job.status !== "running") {
    res.write("data: [DONE]\n\n");
    res.end();
    return;
  }

  job.subscribers.add(res);
  res.on("close", () => {
    job.subscribers.delete(res);
  });
});

async function startServer(): Promise<void> {
  if (process.env.NODE_ENV === "production" && fs.existsSync(DIST_DIR)) {
    app.use(express.static(DIST_DIR));
    app.get("/{*path}", (_req, res) => {
      res.sendFile(path.join(DIST_DIR, "index.html"));
    });
  } else {
    const { createServer } = await import("vite");
    const vite = await createServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  const server = app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
  server.requestTimeout = 0;
  server.headersTimeout = 60000;
  server.keepAliveTimeout = 65000;
}

void startServer();
