/**
 * Chat updates arrive asynchronously (tokens, metadata, scores), and other messages can be appended
 * in the meantime, so a message is always addressed by id, never by its position.
 */
export function patchMessage<T extends { id: string }>(messages: T[], id: string, patch: Partial<T>): T[] {
  return messages.map((m) => (m.id === id ? { ...m, ...patch } : m));
}

let lastId = 0;

/** Unique within this page. Not crypto.randomUUID: that is missing over plain HTTP on a network address. */
export function newMessageId(): string {
  return `m${++lastId}`;
}
