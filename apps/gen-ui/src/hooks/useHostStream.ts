import { useCallback, useRef, useState } from "react";
import type { ErrorEvent, InputRequest } from "@ahoge/genai/protocol";

type Event = { type: string };
type Warning = { type: "warning"; code: string; message: string };

export interface HostStreamState<E extends Event> {
  running: boolean;
  progress?: Extract<E, { type: "progress" }>;
  warnings: Warning[];
  /** Pending input request; cleared by the next event. Answer it with `host.respond`. */
  request?: InputRequest;
  result?: E;
  error?: ErrorEvent["error"];
}

/** Consume a host event stream: latest progress, warnings, input request, terminal result or error, cancel. */
export function useHostStream<E extends Event>() {
  const [state, setState] = useState<HostStreamState<E>>({ running: false, warnings: [] });
  const controller = useRef<AbortController | undefined>(undefined);

  const start = useCallback(async (open: (signal: AbortSignal) => AsyncIterable<E | ErrorEvent>) => {
    controller.current?.abort();
    const abort = new AbortController();
    controller.current = abort;
    setState({ running: true, warnings: [] });
    let terminal: E | undefined;
    for await (const event of open(abort.signal)) {
      // A newer `start` (or `reset`) replaced this stream: drop its remaining events.
      if (controller.current !== abort) return undefined;
      if (event.type === "input-required") {
        setState((s) => ({ ...s, request: (event as unknown as { request: InputRequest }).request }));
        continue;
      }
      setState((s) => (s.request ? { ...s, request: undefined } : s));
      if (event.type === "progress") setState((s) => ({ ...s, progress: event as HostStreamState<E>["progress"] }));
      else if (event.type === "warning") setState((s) => ({ ...s, warnings: [...s.warnings, event as unknown as Warning] }));
      else if (event.type === "error") {
        setState((s) => ({ ...s, running: false, request: undefined, error: (event as ErrorEvent).error }));
        return undefined;
      } else {
        terminal = event as E;
        setState((s) => ({ ...s, running: false, result: terminal }));
      }
    }
    if (controller.current === abort) setState((s) => ({ ...s, running: false, request: undefined }));
    return terminal;
  }, []);

  const cancel = useCallback(() => controller.current?.abort(), []);
  /** Hide the request once answered (the stream continues). */
  const answered = useCallback(() => setState((s) => ({ ...s, request: undefined })), []);

  const reset = useCallback(() => {
    controller.current?.abort();
    controller.current = undefined;
    setState({ running: false, warnings: [] });
  }, []);

  return { ...state, start, cancel, answered, reset };
}
