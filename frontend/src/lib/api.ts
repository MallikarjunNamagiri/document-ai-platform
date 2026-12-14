/**
 * Backend base URL. Set NEXT_PUBLIC_API_URL in Vercel (Project Settings -> Environment Variables)
 * or in frontend/.env.local for local dev. It is inlined at build time, so redeploy after changing it.
 * Read at call time (not module load) and normalised to have no trailing slash.
 */
function apiBase(): string {
  return (process.env.NEXT_PUBLIC_API_URL || "").replace(/\/+$/, "");
}

/**
 * Builds a human-readable message from a failed response. FastAPI sends {"detail": "..."};
 * proxies/platforms (Vercel, Render) send plain text or HTML, which must not be swallowed.
 */
async function readError(response: Response, fallback: string): Promise<string> {
  const raw = await response.text().catch(() => "");
  try {
    const detail = JSON.parse(raw)?.detail;
    if (typeof detail === "string" && detail) return detail;
  } catch {
    // not JSON - fall through
  }
  if (response.status === 413) {
    return "The file is too large for the server (HTTP 413).";
  }
  if (response.status === 404 && !apiBase()) {
    return "API URL is not configured. Set NEXT_PUBLIC_API_URL in your Vercel project's Environment Variables and redeploy (HTTP 404).";
  }
  const body = raw.trim().slice(0, 200);
  return body ? `${fallback} (HTTP ${response.status}): ${body}` : `${fallback} (HTTP ${response.status})`;
}

export interface SystemStatus {
  llm_provider: string;
  llm_configured?: boolean;
  llm_connected: boolean;
  model: string;
  vector_db: string;
  vector_configured?: boolean;
  /** Ready | Unavailable | Not configured */
  vector_status: string;
  retrieval: string;
  guardrail: string;
  evaluation: string;
  semantic_cache_count: string;
  match_threshold: string;
}

export interface DocumentListResponse {
  files: string[];
  active_document: string | null;
}

export interface DocumentActionResponse {
  name: string;
  hash: string;
  chunks: number;
}

/** A score is null when it could not be computed (e.g. the judge LLM failed, or no reference answer was given). */
export interface RagasMetrics {
  faithfulness: number | null;
  context_relevancy: number | null;
  answer_correctness: number | null;
  status: string;
}

/**
 * Retrieves the live engine and runtime telemetry status
 */
export async function fetchSystemStatus(): Promise<SystemStatus> {
  const response = await fetch(`${apiBase()}/api/status`);
  if (!response.ok) {
    throw new Error("Failed to fetch system status");
  }
  return response.json();
}

/**
 * Fetches all available PDF documents in the backend data directory
 */
export async function fetchAvailableDocuments(): Promise<DocumentListResponse> {
  const response = await fetch(`${apiBase()}/api/documents`);
  if (!response.ok) {
    throw new Error("Failed to fetch available documents");
  }
  return response.json();
}

/**
 * Selects and mounts an existing document from backend storage
 */
export async function selectDocument(filename: string): Promise<DocumentActionResponse> {
  const response = await fetch(`${apiBase()}/api/documents/select`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename }),
  });
  if (!response.ok) {
    throw new Error(await readError(response, "Failed to select document"));
  }
  return response.json();
}

/**
 * Uploads a new PDF document and indexes it into the vector store
 */
export async function uploadDocument(file: File): Promise<DocumentActionResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${apiBase()}/api/upload`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error(await readError(response, "Failed to upload document"));
  }

  return response.json();
}

export interface ChatSource {
  source?: string | null;
  page?: number;
}

/** The final `meta` event of a chat stream. */
export interface ChatMeta {
  type?: string;
  cached: boolean;
  score?: number;
  sources: ChatSource[];
  contexts?: string[];
}

export interface ChatHistoryTurn {
  role: string;
  content: string;
}

/** One decoded server-sent event: the joined `data:` lines of a single event block. */
export interface SseEvent {
  data: string;
}

/**
 * Incremental Server-Sent Events parser. Network reads do not line up with event boundaries: one read can hold
 * half an event, or several. Text is buffered across `push()` calls and an event is only emitted once its
 * terminating blank line has arrived. Handles LF, CRLF and bare CR line endings (including a CRLF split
 * between two reads), multi-line `data:` fields and comment lines. `flush()` emits a final event that the
 * stream ended without terminating, so valid trailing data is never dropped.
 */
export function createSseParser() {
  let buffer = "";
  let data: string[] = [];

  const takeLine = (final: boolean): string | null => {
    const m = /\r\n|\n|\r/.exec(buffer);
    if (!m) return null;
    // A lone "\r" at the very end may be the first half of a "\r\n" split across reads: wait for more.
    if (m[0] === "\r" && m.index === buffer.length - 1 && !final) return null;
    const line = buffer.slice(0, m.index);
    buffer = buffer.slice(m.index + m[0].length);
    return line;
  };

  const consume = (events: SseEvent[], final: boolean) => {
    for (let line = takeLine(final); line !== null; line = takeLine(final)) {
      if (line === "") {
        if (data.length) events.push({ data: data.join("\n") });
        data = [];
      } else if (line.startsWith("data:")) {
        const value = line.slice(5);
        data.push(value.startsWith(" ") ? value.slice(1) : value);
      }
      // other fields (event:, id:, retry:) and ":" comments are not used by this API
    }
  };

  return {
    push(chunk: string): SseEvent[] {
      buffer += chunk;
      const events: SseEvent[] = [];
      consume(events, false);
      return events;
    },
    flush(): SseEvent[] {
      const events: SseEvent[] = [];
      consume(events, true);
      if (buffer) {
        if (buffer.startsWith("data:")) data.push(buffer.slice(5).replace(/^ /, ""));
        buffer = "";
      }
      if (data.length) events.push({ data: data.join("\n") });
      data = [];
      return events;
    },
  };
}

/**
 * Reads an SSE response body and calls `onToken` / `onComplete` for the backend's `token` and `meta` events.
 * Resolves on `[DONE]` or end of stream; throws on a server `error` event, a stream failure, or an abort.
 * Pass an AbortSignal to cancel: the reader is cancelled and the promise rejects with an AbortError.
 */
export async function readChatStream(
  body: ReadableStream<Uint8Array>,
  onToken: (token: string) => void,
  onComplete: (metadata: ChatMeta) => void,
  signal?: AbortSignal
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const parser = createSseParser();

  const abort = () => {
    reader.cancel().catch(() => {});
  };
  if (signal?.aborted) {
    abort();
    throw new DOMException("The request was cancelled.", "AbortError");
  }
  signal?.addEventListener("abort", abort, { once: true });

  /** Returns true when the stream is finished ([DONE]). */
  const handle = (events: SseEvent[]): boolean => {
    for (const event of events) {
      const raw = event.data.trim();
      if (raw === "[DONE]") return true;
      let payload: { type?: string; content?: string; message?: string } & Partial<ChatMeta>;
      try {
        payload = JSON.parse(raw);
      } catch {
        continue; // not JSON: nothing this client understands
      }
      if (payload.type === "token") onToken(payload.content ?? "");
      else if (payload.type === "meta") onComplete(payload as ChatMeta);
      else if (payload.type === "error") throw new Error(payload.message || "The answer could not be completed.");
    }
    return false;
  };

  try {
    while (true) {
      let result: ReadableStreamReadResult<Uint8Array>;
      try {
        result = await reader.read();
      } catch {
        if (signal?.aborted) throw new DOMException("The request was cancelled.", "AbortError");
        throw new Error("The connection was lost while the answer was streaming.");
      }
      if (signal?.aborted) throw new DOMException("The request was cancelled.", "AbortError");
      if (result.done) {
        handle(parser.push(decoder.decode()));
        handle(parser.flush());
        return;
      }
      if (handle(parser.push(decoder.decode(result.value, { stream: true })))) {
        await reader.cancel().catch(() => {});
        return;
      }
    }
  } finally {
    signal?.removeEventListener("abort", abort);
    reader.releaseLock?.();
  }
}

/**
 * Streams tokens and metadata via Server-Sent Events (SSE)
 */
export async function streamChatResponse(
  question: string,
  docHash: string,
  chatHistory: ChatHistoryTurn[],
  onToken: (token: string) => void,
  onComplete: (metadata: ChatMeta) => void,
  signal?: AbortSignal
) {
  // The backend only reads the last few turns, so send just those (role + text, not sources or contexts).
  const history = chatHistory
    .slice(-6)
    .map((m) => ({ role: m.role, content: String(m.content ?? "") }));

  const response = await fetch(`${apiBase()}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      document_hash: docHash,
      chat_history: history,
    }),
    signal,
  });

  if (!response.ok) {
    throw new Error(await readError(response, "Error streaming response"));
  }

  if (!response.body) return;
  await readChatStream(response.body, onToken, onComplete, signal);
}

export async function evaluateTurn(
  question: string,
  answer: string,
  contexts: string[]
): Promise<RagasMetrics> {
  const response = await fetch(`${apiBase()}/api/evaluate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, answer, contexts }),
  });
  if (!response.ok) {
    throw new Error("Evaluation request failed");
  }
  return response.json();
}

