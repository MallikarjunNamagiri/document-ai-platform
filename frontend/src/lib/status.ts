import type { SystemStatus } from "./api";

/**
 * Labels for the engine card. Only what the backend reports is shown: before it answers (or if it
 * cannot be reached) the card shows a dash instead of claiming a capability.
 */
export function engineLabels(status: Partial<SystemStatus> | null) {
  return {
    evaluation: status?.evaluation || "—",
    retrieval: status?.retrieval || "—",
    guardrail: status?.guardrail || "—",
    canEvaluate: status?.evaluation === "RAGAS",
  };
}
