import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type { Response } from "express";

export type MessagePart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string; detail?: string } }
  | Record<string, unknown>;

export interface ChatMessage {
  role: "user" | "assistant" | "system";
  content: string | MessagePart[];
  thinking?: string;
  reasoning_content?: string;
  isError?: boolean;
}

export interface JobSummary {
  job_id: string;
  conversation_id: string;
  status: "running" | "completed" | "failed" | "cancelled";
  response_content: string;
  response_reasoning: string;
  error?: string;
  last_event_id: number;
}

export interface ConversationRecord {
  conversation_id: string;
  title: string;
  messages: ChatMessage[];
  updated_at: string;
  latest_job: JobSummary | null;
}

export interface JobEvent {
  id: number;
  data: Record<string, unknown>;
}

export interface ActiveJob {
  job_id: string;
  conversation_id: string;
  status: "running" | "completed" | "failed" | "cancelled";
  response_content: string;
  response_reasoning: string;
  error?: string;
  events: JobEvent[];
  subscribers: Set<Response>;
  abortController: AbortController;
  interactionId?: string;
  stoppedByUser: boolean;
  redirectMessage: string | MessagePart[] | null;
  messagesSnapshot: ChatMessage[];
}

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const DATA_DIR = path.resolve(process.cwd(), "data");
const STORE_FILE = path.join(DATA_DIR, "conversations.json");

const conversations = new Map<string, ConversationRecord>();
const jobs = new Map<string, ActiveJob>();
const artifacts = new Map<string, { name: string; mimeType: string; data: Buffer }>();

function loadFromDisk(): void {
  try {
    if (!fs.existsSync(STORE_FILE)) return;
    const raw = fs.readFileSync(STORE_FILE, "utf8");
    const parsed = JSON.parse(raw) as ConversationRecord[];
    if (!Array.isArray(parsed)) return;
    for (const item of parsed) {
      if (item && typeof item.conversation_id === "string" && UUID_RE.test(item.conversation_id)) {
        if (item.latest_job && item.latest_job.status === "running") {
          item.latest_job.status = "cancelled";
        }
        conversations.set(item.conversation_id, item);
      }
    }
  } catch {
    // Ignore corrupt store on startup
  }
}

function saveToDisk(): void {
  try {
    fs.mkdirSync(DATA_DIR, { recursive: true });
    const list = listConversations();
    fs.writeFileSync(STORE_FILE, JSON.stringify(list, null, 2), "utf8");
  } catch {
    // Ignore disk write failures
  }
}

loadFromDisk();

export function isValidUuid(id: unknown): id is string {
  return typeof id === "string" && UUID_RE.test(id);
}

export function resolveConversationId(requested?: string | null): string {
  if (isValidUuid(requested)) return requested;
  return crypto.randomUUID();
}

export function extractMessageText(content: string | MessagePart[]): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const chunks: string[] = [];
  for (const part of content) {
    if (part && part.type === "text" && typeof part.text === "string") {
      chunks.push(part.text);
    }
  }
  return chunks.join("\n");
}

export function deriveTitle(messages: ChatMessage[]): string {
  for (const msg of messages) {
    if (msg.role === "user") {
      const text = extractMessageText(msg.content).trim();
      if (text) return text.slice(0, 80);
      if (Array.isArray(msg.content) && msg.content.some((p) => p && p.type === "image_url")) {
        return "Képelemzés";
      }
    }
  }
  return "Beszélgetés";
}

export function listConversations(): ConversationRecord[] {
  return Array.from(conversations.values()).sort(
    (a, b) => Date.parse(b.updated_at || "") - Date.parse(a.updated_at || "")
  );
}

export function getConversation(id: string): ConversationRecord | undefined {
  return conversations.get(id);
}

export function upsertConversation(
  conversationId: string,
  messages: ChatMessage[],
  latestJob: JobSummary | null = null
): ConversationRecord {
  const existing = conversations.get(conversationId);
  const record: ConversationRecord = {
    conversation_id: conversationId,
    title: deriveTitle(messages) || existing?.title || "Beszélgetés",
    messages: messages.slice(),
    updated_at: new Date().toISOString(),
    latest_job: latestJob ?? existing?.latest_job ?? null,
  };
  conversations.set(conversationId, record);
  saveToDisk();
  return record;
}

export function deleteConversation(id: string): boolean {
  const removed = conversations.delete(id);
  if (removed) saveToDisk();
  return removed;
}

export function createJob(conversationId: string, messagesSnapshot: ChatMessage[]): ActiveJob {
  const job: ActiveJob = {
    job_id: crypto.randomUUID(),
    conversation_id: conversationId,
    status: "running",
    response_content: "",
    response_reasoning: "",
    events: [],
    subscribers: new Set<Response>(),
    abortController: new AbortController(),
    stoppedByUser: false,
    redirectMessage: null,
    messagesSnapshot: messagesSnapshot.slice(),
  };
  jobs.set(job.job_id, job);
  return job;
}

export function getJob(jobId: string): ActiveJob | undefined {
  return jobs.get(jobId);
}

export function toJobSummary(job: ActiveJob): JobSummary {
  return {
    job_id: job.job_id,
    conversation_id: job.conversation_id,
    status: job.status,
    response_content: job.response_content,
    response_reasoning: job.response_reasoning,
    error: job.error,
    last_event_id: job.events.length ? job.events[job.events.length - 1].id : 0,
  };
}

export function emitJobEvent(job: ActiveJob, data: Record<string, unknown>): void {
  const id = job.events.length + 1;
  const event: JobEvent = { id, data };
  job.events.push(event);
  const payload = `id: ${id}\ndata: ${JSON.stringify(data)}\n\n`;
  for (const res of job.subscribers) {
    if (!res.writableEnded) {
      res.write(payload);
    }
  }
}

export function closeJobSubscribers(job: ActiveJob): void {
  for (const res of job.subscribers) {
    if (!res.writableEnded) {
      res.write("data: [DONE]\n\n");
      res.end();
    }
  }
  job.subscribers.clear();
}

export function getArtifact(id: string) {
  return artifacts.get(id);
}
