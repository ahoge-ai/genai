export type ErrorCode =
  | "not-initialized"
  | "no-webnn"
  | "unsupported"
  | "no-precision"
  | "no-reader"
  | "corrupt-file"
  | "no-match"
  | "unsupported-variant"
  | "incomplete"
  | "mismatch"
  | "conflict"
  | "permission-required"
  | "declined"
  | "missing-files"
  | "unknown-model"
  | "download-failed"
  | "write-failed"
  | "not-loaded"
  | "invalid-input"
  | "out-of-memory"
  | "aborted";

export class HostError extends Error {
  readonly code: ErrorCode;
  readonly details?: Record<string, unknown>;

  constructor(code: ErrorCode, message: string, details?: Record<string, unknown>) {
    super(message);
    this.name = "HostError";
    this.code = code;
    this.details = details;
  }

  toJSON() {
    return { code: this.code, message: this.message, details: this.details };
  }
}

export function isHostError(value: unknown): value is HostError {
  return value instanceof HostError;
}
