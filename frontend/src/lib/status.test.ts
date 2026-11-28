import { describe, expect, it } from "vitest";
import { engineLabels } from "./status";

describe("engineLabels", () => {
  it("shows what the backend reports", () => {
    expect(
      engineLabels({ evaluation: "RAGAS", retrieval: "Vector (top 4)", guardrail: "Not enabled" })
    ).toEqual({ evaluation: "RAGAS", retrieval: "Vector (top 4)", guardrail: "Not enabled", canEvaluate: true });
  });

  it("claims nothing before the backend has answered", () => {
    expect(engineLabels(null)).toEqual({ evaluation: "—", retrieval: "—", guardrail: "—", canEvaluate: false });
  });

  it("does not request scoring when evaluation is not enabled", () => {
    expect(engineLabels({ evaluation: "Not enabled" }).canEvaluate).toBe(false);
  });
});
