import { GoogleGenAI } from "@google/genai";
import { runDeepResearchSubagent } from "./research.ts";
import type { ChatMessage, MessagePart } from "./store.ts";

export const MODEL_NAME = "models/gemini-4-hydrogen";

const SYSTEM_INSTRUCTION =
  "Segítőkész, pontos és közérthető AI asszisztens vagy. Válaszolj a felhasználó nyelvén (alapértelmezés szerint magyarul), világos szerkezettel és Markdown formázással, amikor az segíti az áttekinthetőséget. Általános ismeretekhez, fogalmi magyarázatokhoz, programozáshoz, matematikához, fordításhoz, szövegíráshoz, köszöntésekhez és a felhasználó által megadott szövegek/fájlok feldolgozásához MINDIG válaszolj közvetlenül eszközök hívása nélkül. A deep_research eszközt KIZÁRÓLAG akkor használd, ha a kérdés kifejezetten friss/valós idejű internetes adatokat, aktuális eseményeket, legújabb verziókat/árakat, nehezen ellenőrizhető külső tényeket igényel, vagy a felhasználó kifejezetten online keresést/kutatást kér. Ha konkrét URL szerepel a kérdésben, használd az url_context eszközt. Ha a deep_research hibával tér vissza, ne próbáld újra ugyanabban a válaszban, hanem támaszkodj a meglévő tudásodra vagy röviden jelezd a hibát.";

const TOOLS = [
  { type: "code_execution" as const },
  { type: "url_context" as const },
  {
    type: "function" as const,
    name: "deep_research",
    description:
      "Runs a broad web search via Octen with an isolated reader subagent. Use ONLY when current/live web information, recent external facts, or explicit user-requested web research is strictly required. NEVER call this for general knowledge, definitions, coding, math, translations, casual chat, or prompts answerable without web search.",
    parameters: {
      type: "object",
      properties: {
        query: {
          type: "string",
          description: "Search query to investigate across multiple web sources.",
        },
        focus: {
          type: "string",
          description: "Optional specific angle, facts, or questions the reader subagent should focus on.",
        },
      },
      required: ["query"],
    },
  },
];

const GENERATION_CONFIG = {
  max_output_tokens: 999999,
  thinking_level: "xhigh" as const,
  thinking_summaries: "auto" as const,
};

let client: GoogleGenAI | null = null;

function getClient(): GoogleGenAI {
  if (!client) {
    client = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: { headers: { "User-Agent": "aistudio-build" } },
    });
  }
  return client;
}

type InteractionContentBlock =
  | { type: "text"; text: string }
  | { type: "image"; mime_type: string; data: string };

type InteractionStep = {
  type: "user_input" | "model_output";
  content: InteractionContentBlock[];
};

function parseDataImageUrl(url: string): { mime_type: string; data: string } | null {
  const match = /^data:(image\/[a-z0-9.+-]+);base64,([A-Za-z0-9+/=_-]+)$/i.exec(url.trim());
  if (!match) return null;
  return { mime_type: match[1].toLowerCase(), data: match[2] };
}

function toContentBlocks(content: string | MessagePart[]): InteractionContentBlock[] {
  if (typeof content === "string") {
    const trimmed = content.trim();
    return trimmed ? [{ type: "text", text: trimmed }] : [];
  }
  if (!Array.isArray(content)) return [];
  const blocks: InteractionContentBlock[] = [];
  for (const part of content) {
    if (!part || typeof part !== "object") continue;
    if (part.type === "text" && typeof part.text === "string" && part.text.trim()) {
      blocks.push({ type: "text", text: part.text });
    } else if (part.type === "image_url" && part.image_url && typeof part.image_url === "object") {
      const url = (part.image_url as { url?: unknown }).url;
      if (typeof url === "string") {
        const parsed = parseDataImageUrl(url);
        if (parsed) {
          blocks.push({ type: "image", mime_type: parsed.mime_type, data: parsed.data });
        }
      }
    }
  }
  return blocks;
}

export function buildInteractionInput(messages: ChatMessage[]): InteractionStep[] {
  const steps: InteractionStep[] = [];
  for (const msg of messages) {
    if (!msg || msg.isError || (msg.role !== "user" && msg.role !== "assistant")) continue;
    const blocks = toContentBlocks(msg.content);
    if (!blocks.length) continue;
    const stepType: "user_input" | "model_output" =
      msg.role === "user" ? "user_input" : "model_output";
    const last = steps[steps.length - 1];
    if (last && last.type === stepType) {
      last.content.push(...blocks);
    } else {
      steps.push({ type: stepType, content: blocks });
    }
  }
  return steps;
}

export interface AgentToolEvent {
  type: "tool_start" | "tool_result";
  call_id?: string;
  tool: string;
  input?: string;
  output?: string;
  status?: "completed" | "error" | "stopped";
}

export interface StreamCallbacks {
  onInteractionCreated?: (interactionId: string) => void;
  onStatus?: (label: string) => void;
  onTextDelta: (text: string) => void;
  onThoughtDelta: (text: string) => void;
  onAgentEvent?: (event: AgentToolEvent) => void;
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve();
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true }
    );
  });
}

export async function cancelGeminiInteraction(interactionId?: string): Promise<void> {
  if (!interactionId) return;
  try {
    await getClient().interactions.cancel(interactionId);
  } catch {
    // Ignore cancellation errors if already completed
  }
}

interface FunctionCallItem {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

async function consumeInteractionTurn(
  ai: GoogleGenAI,
  interactionId: string,
  callbacks: StreamCallbacks,
  signal: AbortSignal
): Promise<{ status: string; functionCalls: FunctionCallItem[] }> {
  let emittedText = false;
  let emittedThought = false;
  let streamEnded = false;
  let lastEventId: string | undefined;

  try {
    const stream = await ai.interactions.get(
      interactionId,
      lastEventId ? { stream: true, last_event_id: lastEventId } : { stream: true },
      { signal }
    );

    for await (const event of stream) {
      if (signal.aborted) break;
      if (event.event_id) lastEventId = event.event_id;

      if (event.event_type === "step.start") {
        const step = event.step as { type?: string; name?: string } | undefined;
        if (step?.type === "thought") {
          callbacks.onStatus?.("Gondolkodás folyamatban");
        } else if (step?.type === "code_execution_call") {
          callbacks.onStatus?.("Kódfuttatás folyamatban");
        } else if (step?.type === "url_context_call") {
          callbacks.onStatus?.("Weboldal tartalmának elemzése");
        } else if (step?.type === "function_call" && step.name === "deep_research") {
          callbacks.onStatus?.("Mélykutatás előkészítése");
        } else if (step?.type === "model_output") {
          callbacks.onStatus?.("Válasz megfogalmazása");
        }
      } else if (event.event_type === "step.delta") {
        const delta = event.delta as Record<string, unknown>;
        const callId = `step-${event.index}`;

        if (delta.type === "text" && typeof delta.text === "string" && delta.text) {
          emittedText = true;
          callbacks.onTextDelta(delta.text);
        } else if (delta.type === "thought_summary") {
          const content = delta.content as { type?: string; text?: string } | undefined;
          if (content && content.type === "text" && typeof content.text === "string" && content.text) {
            emittedThought = true;
            callbacks.onThoughtDelta(content.text);
          }
        } else if (delta.type === "code_execution_call") {
          const args = delta.arguments as { language?: string; code?: string } | undefined;
          const formatted = args?.code
            ? `${args.language ? `# ${args.language}\n` : ""}${args.code}`
            : JSON.stringify(args ?? {}, null, 2);
          callbacks.onAgentEvent?.({
            type: "tool_start",
            call_id: callId,
            tool: "code_execution",
            input: formatted,
          });
        } else if (delta.type === "code_execution_result") {
          callbacks.onAgentEvent?.({
            type: "tool_result",
            call_id: callId,
            tool: "code_execution",
            output: typeof delta.result === "string" ? delta.result : JSON.stringify(delta.result ?? ""),
            status: delta.is_error ? "error" : "completed",
          });
        } else if (delta.type === "url_context_call") {
          callbacks.onAgentEvent?.({
            type: "tool_start",
            call_id: callId,
            tool: "url_context",
            input: JSON.stringify(delta.arguments ?? {}, null, 2),
          });
        } else if (delta.type === "url_context_result") {
          callbacks.onAgentEvent?.({
            type: "tool_result",
            call_id: callId,
            tool: "url_context",
            output: JSON.stringify(delta.result ?? [], null, 2),
            status: delta.is_error ? "error" : "completed",
          });
        }
      } else if (event.event_type === "interaction.completed") {
        streamEnded = true;
        break;
      } else if (event.event_type === "error") {
        const errObj = (event as { error?: { message?: string } }).error;
        throw new Error(errObj?.message || "A Gemini modell hibával tért vissza.");
      }
    }
  } catch (err) {
    if (signal.aborted) {
      await cancelGeminiInteraction(interactionId);
      throw err;
    }
  }

  let pollErrors = 0;
  while (!signal.aborted) {
    let current;
    try {
      current = await ai.interactions.get(interactionId, undefined, { signal });
      pollErrors = 0;
    } catch (err) {
      if (signal.aborted) break;
      pollErrors += 1;
      if (pollErrors >= 6) throw err;
      await sleep(3000, signal);
      continue;
    }

    if (current.status === "requires_action") {
      const steps = Array.isArray(current.steps) ? current.steps : [];
      const functionCalls: FunctionCallItem[] = [];
      for (const step of steps) {
        const st = step as { type?: string; id?: string; name?: string; arguments?: Record<string, unknown> };
        if (st.type === "function_call" && st.id && st.name) {
          functionCalls.push({
            id: st.id,
            name: st.name,
            arguments: st.arguments ?? {},
          });
        }
      }
      return { status: "requires_action", functionCalls };
    }
    if (current.status === "completed") {
      if (!emittedThought && Array.isArray(current.steps)) {
        for (const step of current.steps as Array<{
          type?: string;
          summary?: Array<{ type?: string; text?: string }>;
        }>) {
          if (step.type === "thought" && Array.isArray(step.summary)) {
            const thoughtText = step.summary
              .filter((c) => c.type === "text" && typeof c.text === "string" && c.text)
              .map((c) => c.text)
              .join("");
            if (thoughtText) {
              callbacks.onThoughtDelta(thoughtText);
              emittedThought = true;
            }
          }
        }
      }
      if (!emittedText && current.output_text) {
        callbacks.onTextDelta(current.output_text);
      } else if (!emittedText && Array.isArray(current.steps)) {
        for (const step of current.steps as Array<{ type?: string; content?: Array<{ type?: string; text?: string }> }>) {
          if (step.type === "model_output" && Array.isArray(step.content)) {
            for (const block of step.content) {
              if (block.type === "text" && block.text) {
                callbacks.onTextDelta(block.text);
                emittedText = true;
              }
            }
          }
        }
      }
      return { status: "completed", functionCalls: [] };
    }
    if (current.status === "failed") {
      const errMsg = current.errors?.[0]?.message || "A modell válasza sikertelen.";
      throw new Error(errMsg);
    }
    if (current.status === "cancelled") {
      return { status: "cancelled", functionCalls: [] };
    }
    if (streamEnded) {
      await sleep(1000, signal);
    } else {
      await sleep(3000, signal);
    }
  }

  await cancelGeminiInteraction(interactionId);
  return { status: "cancelled", functionCalls: [] };
}

export async function streamGeminiInteraction(
  messages: ChatMessage[],
  callbacks: StreamCallbacks,
  signal: AbortSignal
): Promise<void> {
  if (!process.env.GEMINI_API_KEY) {
    throw new Error("Hiányzik a GEMINI_API_KEY környezeti változó.");
  }

  const input = buildInteractionInput(messages);
  if (!input.length) {
    throw new Error("Üres beszélgetési előzmény.");
  }

  callbacks.onStatus?.("Háttérfeladat indítása");

  const ai = getClient();
  let current = await ai.interactions.create(
    {
      model: MODEL_NAME,
      input: input as never,
      system_instruction: SYSTEM_INSTRUCTION,
      background: true,
      tools: TOOLS as never,
      generation_config: GENERATION_CONFIG as never,
    } as never,
    { signal }
  );

  callbacks.onInteractionCreated?.(current.id);
  callbacks.onStatus?.("Mély gondolkodás folyamatban (háttérfeladat aktív)");

  let deepResearchErrorOccurred = false;
  let deepResearchCalls = 0;

  while (!signal.aborted) {
    const turn = await consumeInteractionTurn(ai, current.id, callbacks, signal);
    if (turn.status !== "requires_action" || !turn.functionCalls.length) {
      break;
    }

    const functionResults = await Promise.all(
      turn.functionCalls.map(async (fc) => {
        if (fc.name === "deep_research") {
          const query = typeof fc.arguments.query === "string" ? fc.arguments.query : "";
          const focus = typeof fc.arguments.focus === "string" ? fc.arguments.focus : undefined;

          if (deepResearchErrorOccurred || deepResearchCalls >= 2) {
            const skipMsg = deepResearchErrorOccurred
              ? "A keresési szolgáltatás jelenleg hibával leállt. Ne hívd újra a deep_research eszközt; válaszolj a meglévő tudásod alapján vagy röviden jelezd a korlátot."
              : "Elérted a körönkénti keresési limitet. Összegezd a már begyűjtött eredményeket és add meg a választ.";
            return {
              type: "function_result" as const,
              call_id: fc.id,
              name: fc.name,
              is_error: true,
              result: skipMsg,
            };
          }

          deepResearchCalls += 1;
          callbacks.onAgentEvent?.({
            type: "tool_start",
            call_id: fc.id,
            tool: "deep_research",
            input: focus ? `${query}\nSzempont: ${focus}` : query,
          });

          try {
            const { summary, resultCount } = await runDeepResearchSubagent(
              ai,
              query,
              focus,
              signal,
              callbacks.onStatus
            );
            callbacks.onAgentEvent?.({
              type: "tool_result",
              call_id: fc.id,
              tool: "deep_research",
              output: `Feldolgozott találatok: ${resultCount} db\n\n${summary}`,
              status: "completed",
            });
            return {
              type: "function_result" as const,
              call_id: fc.id,
              name: fc.name,
              result: summary,
            };
          } catch (err) {
            deepResearchErrorOccurred = true;
            const message = err instanceof Error ? err.message : "Deep Research hiba.";
            callbacks.onAgentEvent?.({
              type: "tool_result",
              call_id: fc.id,
              tool: "deep_research",
              output: message,
              status: "error",
            });
            return {
              type: "function_result" as const,
              call_id: fc.id,
              name: fc.name,
              is_error: true,
              result: `${message}\nNe próbáld újra a deep_research eszközt ebben a körben; válaszolj a meglévő tudásod alapján, vagy röviden jelezd a keresési hibát.`,
            };
          }
        }

        return {
          type: "function_result" as const,
          call_id: fc.id,
          name: fc.name,
          is_error: true,
          result: `Ismeretlen eszköz: ${fc.name}`,
        };
      })
    );

    callbacks.onStatus?.("Eredmények beépítése a válaszba");
    current = await ai.interactions.create(
      {
        model: MODEL_NAME,
        previous_interaction_id: current.id,
        input: functionResults as never,
        background: true,
        tools: TOOLS as never,
        generation_config: GENERATION_CONFIG as never,
      } as never,
      { signal }
    );
    callbacks.onInteractionCreated?.(current.id);
  }
}
