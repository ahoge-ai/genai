import { useCallback, useRef, useState } from "react";
import type { ErrorEvent } from "@ahoge/genai/protocol";

type Event = { type: string };
type Warning = { type: "warning"; code: string; message: string };

export interface HostStreamState<E extends Event> {
  running: boolean;
  progress?: Extract<E, { type: "progress" }>;
  warnings: Warning[];
  result?: E;
  error?: ErrorEvent["error"];
}

/** Consume a host event stream: latest progress, warnings, terminal result or error, cancel. */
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
      if (event.type === "progress") setState((s) => ({ ...s, progress: event as HostStreamState<E>["progress"] }));
      else if (event.type === "warning") setState((s) => ({ ...s, warnings: [...s.warnings, event as unknown as Warning] }));
      else if (event.type === "error") {
        setState((s) => ({ ...s, running: false, error: (event as ErrorEvent).error }));
        return undefined;
      } else {
        terminal = event as E;
        setState((s) => ({ ...s, running: false, result: terminal }));
      }
    }
    setState((s) => ({ ...s, running: false }));
    return terminal;
  }, []);

  const cancel = useCallback(() => controller.current?.abort(), []);

  return { ...state, start, cancel };
}
