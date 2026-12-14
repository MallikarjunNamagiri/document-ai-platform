import { describe, expect, it, vi } from "vitest";
import { createSseParser, readChatStream, type ChatMeta } from "./api";

const ev = (obj: unknown) => `data: ${JSON.stringify(obj)}\n\n`;

function streamOf(chunks: (string | Error)[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  let i = 0;
  return new ReadableStream({
    pull(controller) {
      if (i >= chunks.length) return controller.close();
      const c = chunks[i++];
      if (c instanceof Error) return controller.error(c);
      controller.enqueue(enc.encode(c));
    },
  });
}

async function collect(chunks: (string | Error)[], signal?: AbortSignal) {
  const tokens: string[] = [];
  const metas: ChatMeta[] = [];
  await readChatStream(streamOf(chunks), (t) => tokens.push(t), (m) => metas.push(m), signal);
  return { tokens, metas };
}

describe("createSseParser", () => {
  it("emits nothing until the blank line that ends an event arrives", () => {
    const p = createSseParser();
    expect(p.push('data: {"a"')).toEqual([]);
    expect(p.push(":1}\n")).toEqual([]);
    expect(p.push("\n")).toEqual([{ data: '{"a":1}' }]);
  });

  it("returns several events from one read", () => {
    const p = createSseParser();
    expect(p.push("data: one\n\ndata: two\n\ndata: thr")).toEqual([{ data: "one" }, { data: "two" }]);
    expect(p.push("ee\n\n")).toEqual([{ data: "three" }]);
  });

  it("gives the same events however the text is cut, byte by byte included", () => {
    const text = ev({ type: "token", content: "héllo" }) + ev({ type: "meta" }) + "data: [DONE]\n\n";
    const whole = createSseParser().push(text);
    const p = createSseParser();
    const pieces = [...text].flatMap((ch) => p.push(ch));
    expect(pieces).toEqual(whole);
    expect(whole).toHaveLength(3);
  });

  it("supports CRLF, including a CRLF split across two reads", () => {
    const p = createSseParser();
    expect(p.push("data: a\r\n\r")).toEqual([]);
    expect(p.push("\ndata: b\r\n\r\n")).toEqual([{ data: "a" }, { data: "b" }]);
  });

  it("supports bare CR line endings", () => {
    const p = createSseParser();
    // a trailing "\r" is held back in case a "\n" follows in the next read; flush releases it at end of stream
    expect(p.push("data: a\r\rdata: b\r\r")).toEqual([{ data: "a" }]);
    expect(p.flush()).toEqual([{ data: "b" }]);
  });

  it("joins multi-line data and ignores comments and other fields", () => {
    expect(createSseParser().push(": keep-alive\nevent: x\nid: 1\ndata: l1\ndata: l2\n\n")).toEqual([{ data: "l1\nl2" }]);
  });

  it("flush emits a final event that was never terminated", () => {
    const p = createSseParser();
    p.push('data: {"type":"meta"}');
    expect(p.flush()).toEqual([{ data: '{"type":"meta"}' }]);
    expect(p.flush()).toEqual([]);
  });
});

describe("readChatStream", () => {
  it("delivers tokens and meta in order across fragmented reads", async () => {
    const full = ev({ type: "token", content: "Hel" }) + ev({ type: "token", content: "lo" }) + ev({ type: "meta", cached: false, sources: [] }) + "data: [DONE]\n\n";
    const chunks = [full.slice(0, 20), full.slice(20, 47), full.slice(47)];
    const { tokens, metas } = await collect(chunks);
    expect(tokens).toEqual(["Hel", "lo"]);
    expect(metas).toEqual([{ type: "meta", cached: false, sources: [] }]);
  });

  it("handles many events arriving in a single read", async () => {
    const { tokens, metas } = await collect([ev({ type: "token", content: "a" }) + ev({ type: "token", content: "b" }) + ev({ type: "meta", cached: true }) + "data: [DONE]\n\n"]);
    expect(tokens).toEqual(["a", "b"]);
    expect(metas).toHaveLength(1);
  });

  it("works with CRLF line endings", async () => {
    const { tokens } = await collect(['data: {"type":"token","content":"x"}\r\n\r\n', "data: [DONE]\r\n\r\n"]);
    expect(tokens).toEqual(["x"]);
  });

  it("stops at [DONE] and ignores whatever follows", async () => {
    const { tokens } = await collect([ev({ type: "token", content: "a" }) + "data: [DONE]\n\n" + ev({ type: "token", content: "late" })]);
    expect(tokens).toEqual(["a"]);
  });

  it("does not drop a final event that lacks its closing blank line", async () => {
    const { metas } = await collect(['data: {"type":"meta","cached":false}']);
    expect(metas).toEqual([{ type: "meta", cached: false }]);
  });

  it("keeps multi-byte characters intact when a read splits them", async () => {
    const bytes = new TextEncoder().encode(ev({ type: "token", content: "日本" }) + "data: [DONE]\n\n");
    const half = 28;
    const stream = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(bytes.slice(0, half));
        c.enqueue(bytes.slice(half));
        c.close();
      },
    });
    const tokens: string[] = [];
    await readChatStream(stream, (t) => tokens.push(t), () => {});
    expect(tokens).toEqual(["日本"]);
  });

  it("skips malformed JSON events without losing later ones", async () => {
    const { tokens } = await collect(["data: {oops\n\n", ev({ type: "token", content: "ok" }), "data: [DONE]\n\n"]);
    expect(tokens).toEqual(["ok"]);
  });

  it("throws the server's message on an in-band error event", async () => {
    await expect(collect([ev({ type: "token", content: "a" }), ev({ type: "error", message: "boom" })])).rejects.toThrow("boom");
  });

  it("turns a reader failure into a clear error", async () => {
    await expect(collect([ev({ type: "token", content: "a" }), new Error("network down")])).rejects.toThrow(/connection was lost/i);
  });

  it("rejects with AbortError and cancels the reader when the signal aborts", async () => {
    const cancel = vi.fn();
    const stream = new ReadableStream<Uint8Array>({ pull: () => new Promise(() => {}), cancel });
    const ac = new AbortController();
    const done = readChatStream(stream, () => {}, () => {}, ac.signal);
    ac.abort();
    await expect(done).rejects.toMatchObject({ name: "AbortError" });
    expect(cancel).toHaveBeenCalled();
  });

  it("rejects immediately if the signal is already aborted", async () => {
    const ac = new AbortController();
    ac.abort();
    await expect(collect([ev({ type: "token", content: "a" })], ac.signal)).rejects.toMatchObject({ name: "AbortError" });
  });
});
