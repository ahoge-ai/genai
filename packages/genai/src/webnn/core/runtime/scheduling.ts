import { HostError } from "../../../protocol";

/** Let the event loop run (UI updates, input) during long main-thread work. */
export function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

export function throwIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) {
    throw signal.reason instanceof HostError ? signal.reason : new HostError("aborted", "Cancelled");
  }
}
