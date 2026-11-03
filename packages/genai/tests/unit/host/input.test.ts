import type { InputRequiredEvent } from "../../../src/protocol";
import { InputBroker } from "../../../src/webnn/input";

function setup() {
  const broker = new InputBroker();
  const events: InputRequiredEvent[] = [];
  const controller = new AbortController();
  return { broker, events, controller, emit: (e: InputRequiredEvent) => events.push(e) };
}

describe("InputBroker", () => {
  it("emits the request and resolves with the answer", async () => {
    const { broker, events, controller, emit } = setup();
    const answer = broker.ask({ kind: "choose", message: "Pick", options: [{ id: "a", label: "A" }] }, emit, controller.signal);
    expect(events).toHaveLength(1);
    const { id, kind } = events[0].request;
    expect(kind).toBe("choose");
    await broker.respond(id, { kind: "choose", id: "a" });
    await expect(answer).resolves.toEqual({ kind: "choose", id: "a" });
    expect(broker.size).toBe(0);
  });

  it("runs onAnswer inside respond, before resolving", async () => {
    const { broker, events, controller, emit } = setup();
    const order: string[] = [];
    const answer = broker
      .ask({ kind: "permission", message: "Grant", target: { type: "app" } }, emit, controller.signal, () => {
        order.push("onAnswer");
      })
      .then(() => order.push("resolved"));
    await broker.respond(events[0].request.id, { kind: "permission", granted: true });
    await answer;
    expect(order).toEqual(["onAnswer", "resolved"]);
  });

  it("does not run onAnswer for declined answers", async () => {
    const { broker, events, controller, emit } = setup();
    const onAnswer = vi.fn();
    const answer = broker.ask({ kind: "permission", message: "Grant", target: { type: "app" } }, emit, controller.signal, onAnswer);
    await broker.respond(events[0].request.id, { kind: "declined" });
    await expect(answer).resolves.toEqual({ kind: "declined" });
    expect(onAnswer).not.toHaveBeenCalled();
  });

  it("rejects unknown ids and mismatched answer kinds", async () => {
    const { broker, events, controller, emit } = setup();
    void broker.ask({ kind: "choose", message: "Pick", options: [] }, emit, controller.signal);
    await expect(broker.respond("nope", { kind: "declined" })).rejects.toMatchObject({ code: "invalid-input" });
    await expect(broker.respond(events[0].request.id, { kind: "confirm-download", confirmed: true })).rejects.toMatchObject({
      code: "invalid-input",
    });
    expect(broker.size).toBe(1);
  });

  it("withdraws the request when the stream is cancelled", async () => {
    const { broker, events, controller, emit } = setup();
    const answer = broker.ask({ kind: "choose", message: "Pick", options: [] }, emit, controller.signal);
    controller.abort(new Error("cancelled"));
    await expect(answer).rejects.toThrow("cancelled");
    expect(broker.size).toBe(0);
    await expect(broker.respond(events[0].request.id, { kind: "declined" })).rejects.toMatchObject({ code: "invalid-input" });
  });
});
