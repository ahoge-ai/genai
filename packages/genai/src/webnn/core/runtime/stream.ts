import { HostError } from "../../../protocol";
import type { ErrorEvent } from "../../../protocol";

const NON_TERMINAL = new Set(["progress", "warning", "input-required"]);

export interface StreamSink<E> {
  emit(event: E): void;
  signal: AbortSignal;
}

/**
 * Turn a producer into an event stream. The producer emits non-terminal events and resolves to the
 * terminal event; thrown errors become a single `error` event. Aborting `signal` or breaking out of
 * iteration cancels the producer via the sink's signal.
 */
export function eventStream<E extends { type: string }>(
  producer: (sink: StreamSink<E>) => Promise<E>,
  signal?: AbortSignal,
): AsyncIterable<E | ErrorEvent> {
  return {
    [Symbol.asyncIterator]() {
      const controller = new AbortController();
      const onAbort = () => controller.abort(signal?.reason);
      if (signal?.aborted) controller.abort(signal.reason);
      else signal?.addEventListener("abort", onAbort, { once: true });

      const queue: (E | ErrorEvent)[] = [];
      let wake: (() => void) | undefined;
      let finished = false;
      const push = (event: E | ErrorEvent) => {
        queue.push(event);
        wake?.();
      };

      producer({ emit: (event) => !finished && push(event), signal: controller.signal })
        .then((terminal) => push(terminal), (err) => push(toErrorEvent(err)))
        .finally(() => {
          finished = true;
          signal?.removeEventListener("abort", onAbort);
          wake?.();
        });

      return {
        async next(): Promise<IteratorResult<E | ErrorEvent>> {
          while (true) {
            const event = queue.shift();
            if (event) {
              const terminal = !NON_TERMINAL.has(event.type);
              if (terminal) finished = true;
              return { value: event, done: false };
            }
            if (finished) return { value: undefined, done: true };
            await new Promise<void>((resolve) => (wake = resolve));
            wake = undefined;
          }
        },
        async return(): Promise<IteratorResult<E | ErrorEvent>> {
          finished = true;
          controller.abort(new HostError("aborted", "Cancelled"));
          signal?.removeEventListener("abort", onAbort);
          return { value: undefined, done: true };
        },
      };
    },
  };
}

export function toErrorEvent(err: unknown): ErrorEvent {
  if (err instanceof HostError) return { type: "error", error: err.toJSON() };
  if (err instanceof DOMException && err.name === "AbortError") {
    return { type: "error", error: { code: "aborted", message: "Cancelled" } };
  }
  const message = err instanceof Error ? err.message : String(err);
  return { type: "error", error: { code: "unsupported", message } };
}
