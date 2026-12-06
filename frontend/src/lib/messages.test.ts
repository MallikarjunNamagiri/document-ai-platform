import { describe, expect, it } from "vitest";
import { patchMessage } from "./messages";

describe("patchMessage", () => {
  it("updates the intended message even after a later one has been appended", () => {
    const messages = [
      { id: "q", content: "question" },
      { id: "a", content: "" },
      { id: "loaded", content: "Loaded file.pdf" },
    ];

    const next = patchMessage(messages, "a", { content: "the answer" });

    expect(next.map((m) => m.content)).toEqual(["question", "the answer", "Loaded file.pdf"]);
  });

  it("does not mutate the previous state", () => {
    const messages = [{ id: "a", content: "" }];

    patchMessage(messages, "a", { content: "the answer" });

    expect(messages[0].content).toBe("");
  });
});
