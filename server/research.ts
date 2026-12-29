import type { GoogleGenAI } from "@google/genai";

const OCTEN_URL = "https://api.octen.ai/broad-search";
const RESULT_FIELDS = ["highlight", "highlights", "url"] as const;

export function buildOctenPayload(query: string) {
  return {
    query,
    max_queries: 30,
    search_options: {
      count: 100,
      safesearch: "off",
      time_basis: "auto",
      highlight: {
        enable: true,
        max_tokens: 256,
      },
      full_content: {
        enable: false,
      },
      include_images: false,
    },
  };
}

export function filterSearchResults(data: unknown): { filteredData: unknown; resultCount: number } {
  let foundResultsArray = false;
  let resultCount = 0;

  function filterNode(node: unknown): unknown {
    if (node && typeof node === "object" && !Array.isArray(node)) {
      const obj = node as Record<string, unknown>;
      const filtered: Record<string, unknown> = {};

      for (const [key, value] of Object.entries(obj)) {
        if (key === "results" && Array.isArray(value)) {
          foundResultsArray = true;
          const filteredResults: Record<string, unknown>[] = [];

          value.forEach((result, index) => {
            if (!result || typeof result !== "object" || Array.isArray(result)) {
              throw new Error(`Entry ${index} in a results array is not a JSON object.`);
            }
            const record = result as Record<string, unknown>;
            resultCount += 1;
            const picked: Record<string, unknown> = {};
            for (const field of RESULT_FIELDS) {
              if (field in record) {
                picked[field] = record[field];
              }
            }
            filteredResults.push(picked);
          });

          filtered[key] = filteredResults;
        } else {
          filtered[key] = filterNode(value);
        }
      }
      return filtered;
    }

    if (Array.isArray(node)) {
      return node.map((item) => filterNode(item));
    }

    return node;
  }

  const filteredData = filterNode(data);
  if (!foundResultsArray) {
    throw new Error("The API response does not contain a results array.");
  }
  return { filteredData, resultCount };
}

export async function fetchFilteredResults(
  query: string,
  signal: AbortSignal
): Promise<{ filteredData: unknown; resultCount: number }> {
  const trimmed = query.trim();
  if (!trimmed) {
    throw new Error("The search query must not be empty.");
  }

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  const apiKey = process.env.OCTEN_API_KEY?.trim();
  if (apiKey) {
    headers["Authorization"] = `Bearer ${apiKey}`;
    headers["X-API-Key"] = apiKey;
  }

  const timeoutSignal = AbortSignal.timeout(25000);
  const combinedSignal = AbortSignal.any([signal, timeoutSignal]);

  const response = await fetch(OCTEN_URL, {
    method: "POST",
    headers,
    body: JSON.stringify(buildOctenPayload(trimmed)),
    signal: combinedSignal,
  });

  const responseText = await response.text();
  if (!response.ok) {
    let detail = "";
    try {
      const parsedErr = JSON.parse(responseText) as { msg?: string; message?: string; error?: string };
      detail = parsedErr.msg || parsedErr.message || parsedErr.error || "";
    } catch {
      detail = responseText.slice(0, 200);
    }
    throw new Error(
      `Octen search request failed with HTTP ${response.status}${detail ? `: ${detail}` : "."}`
    );
  }

  let data: unknown;
  try {
    data = JSON.parse(responseText);
  } catch {
    throw new Error("The Octen API returned invalid JSON.");
  }

  return filterSearchResults(data);
}

export async function runDeepResearchSubagent(
  ai: GoogleGenAI,
  query: string,
  focus: string | undefined,
  signal: AbortSignal,
  onStatus?: (label: string) => void
): Promise<{ summary: string; resultCount: number }> {
  onStatus?.(`Deep Research: keresés (${query})`);
  const { filteredData, resultCount } = await fetchFilteredResults(query, signal);

  onStatus?.(`Deep Research subagent: ${resultCount} találat feldolgozása`);
  const serializedResults = JSON.stringify(filteredData);

  const subagentPrompt = [
    `Kutatási lekérdezés: ${query}`,
    focus ? `Kiemelt szempontok: ${focus}` : "",
    "",
    "Octen keresési találatok (csak highlight, highlights, url mezők):",
    serializedResults,
    "",
    "Feladat: Olvasd el az összes fenti találatot ebben az elkülönített kontextusban, szűrd ki a zajt, vesd össze az információkat, és készíts egy tömör, jól strukturált kutatási összefoglalót a fő modell számára.",
    "Követelmények:",
    "- Csak a találatokban szereplő tényeket és URL-eket használd.",
    "- Tartalmazza a kulcsállításokat, számadatokat, dátumokat, esetleges ellentmondásokat és minden releváns forrás URL-t Markdown linkként vagy listában.",
    "- Legyen tömör és sűrű, hogy a fő modell kontextusablaka tiszta maradjon.",
  ]
    .filter(Boolean)
    .join("\n");

  const interaction = await ai.interactions.create(
    {
      model: "gemini-3.5-flash-lite",
      input: subagentPrompt,
      system_instruction:
        "Te egy dedikált Deep Research olvasó subagent vagy. A feladatod nagy mennyiségű keresési találat feldolgozása és tömör, pontos, forrásokkal ellátott kivonat készítése a fő modell számára.",
      generation_config: {
        max_output_tokens: 8192,
      },
      store: false,
    } as never,
    { signal }
  );

  const summary =
    interaction.output_text?.trim() ||
    "A subagent nem talált feldolgozható választ a keresési eredményekben.";

  return { summary, resultCount };
}
