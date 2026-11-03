import { HostError, type InputAnswer, type InputRequest, type InputRequestBody, type InputRequiredEvent } from "../protocol";

interface Pending {
  request: InputRequest;
  /** Runs inside `respond`, before anything else is awaited (user-gesture-bound calls). */
  onAnswer?: (answer: InputAnswer) => Promise<void> | void;
  resolve(answer: InputAnswer): void;
  reject(err: unknown): void;
}

/**
 * Input requests (R18): a stream emits `input-required` and waits; the client answers with
 * `respond`. Cancelling the stream withdraws the request.
 */
export class InputBroker {
  private readonly pending = new Map<string, Pending>();

  /** Emit a request on the calling stream and wait for its answer. */
  ask(
    body: InputRequestBody,
    emit: (event: InputRequiredEvent) => void,
    signal: AbortSignal,
    onAnswer?: Pending["onAnswer"],
  ): Promise<InputAnswer> {
    if (signal.aborted) return Promise.reject(signal.reason);
    const request = { ...body, id: crypto.randomUUID() } as InputRequest;
    return new Promise<InputAnswer>((resolve, reject) => {
      const withdraw = () => {
        this.pending.delete(request.id);
        reject(signal.reason ?? new HostError("aborted", "Cancelled"));
      };
      signal.addEventListener("abort", withdraw, { once: true });
      this.pending.set(request.id, {
        request,
        onAnswer,
        resolve: (answer) => {
          signal.removeEventListener("abort", withdraw);
          resolve(answer);
        },
        reject: (err) => {
          signal.removeEventListener("abort", withdraw);
          reject(err);
        },
      });
      emit({ type: "input-required", request });
    });
  }

  async respond(id: string, answer: InputAnswer): Promise<void> {
    const entry = this.pending.get(id);
    if (!entry) throw new HostError("invalid-input", `No pending input request with id ${id}`, { requestId: id });
    if (answer.kind !== "declined" && answer.kind !== entry.request.kind) {
      throw new HostError("invalid-input", `Expected a "${entry.request.kind}" answer, got "${answer.kind}"`, { requestId: id });
    }
    this.pending.delete(id);
    try {
      if (answer.kind !== "declined") await entry.onAnswer?.(answer);
    } catch (err) {
      entry.reject(err);
      throw err;
    }
    entry.resolve(answer);
  }

  get size(): number {
    return this.pending.size;
  }
}

/** A stream-bound `ask`; one request is pending at a time because callers await each answer. */
export type Ask = (body: InputRequestBody, onAnswer?: Pending["onAnswer"]) => Promise<InputAnswer>;
