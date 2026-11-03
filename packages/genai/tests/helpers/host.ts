import type { InputAnswer, InputRequest } from "../../src/protocol";
import { defineComponent, defineFileComponent } from "../../src/webnn/core/component";
import { prefixScheme } from "../../src/webnn/core/weights/naming";
import { BrowserImageHost, type BrowserImageHostOptions } from "../../src/webnn/host";
import { defineImagePipeline } from "../../src/webnn/image/pipeline";
import { memoryStore } from "../../src/webnn/roots";
import { fakeDirectory, makeSafetensors } from "./fs-handles";

type Answerer = (request: InputRequest) => InputAnswer;

/** Collect a stream's events, answering input requests with `answer`. */
export async function drive<E extends { type: string }>(
  host: BrowserImageHost,
  stream: AsyncIterable<E>,
  answer: Answerer = () => ({ kind: "declined" }),
): Promise<E[]> {
  const events: E[] = [];
  for await (const event of stream) {
    events.push(event);
    if (event.type === "input-required") {
      const { request } = event as unknown as { request: InputRequest };
      await host.respond(request.id, answer(request));
    }
  }
  return events;
}

export function requests<E extends { type: string }>(events: E[]): InputRequest[] {
  return events.flatMap((e) => (e.type === "input-required" ? [(e as unknown as { request: InputRequest }).request] : []));
}

export function terminal<E extends { type: string }>(events: E[]): E {
  return events.at(-1)!;
}

/** Tiny pipeline: a graph component `net` (prefix `stub.net.`) and a file component `vocab`. */
export const stubNet = defineComponent({
  id: "net",
  label: "Net",
  inputs: () => ({}),
  outputs: () => ({}),
  weights: { "w.weight": { dataType: "float32", shape: [2, 2] } },
  mapping: [prefixScheme("stub-file", "stub.net."), prefixScheme("stub-folder", "", { folder: "net" })],
  sources: [{ source: { type: "hf", repo: "stub/net" }, files: ["net/config.json", "net/model.safetensors"], scheme: "stub-folder" }],
  ops: [],
  shapeDependent: false,
  build: () => ({}),
});

export const stubVocab = defineFileComponent({
  id: "vocab",
  label: "Vocabulary",
  folder: "vocab",
  layouts: [{ id: "vocab-json", files: ["vocab.json"] }],
  sources: [{ source: { type: "hf", repo: "stub/vocab" }, files: ["vocab.json"], scheme: "vocab-json" }],
  parse: async (files) => JSON.parse(await files["vocab.json"].text()) as Record<string, number>,
});

export function stubPipeline(id = "stub", detectPrefix = "stub.") {
  return defineImagePipeline({
    id,
    name: `Stub ${id}`,
    components: [stubNet],
    files: [stubVocab],
    shape: { width: { multipleOf: 8, min: 8, max: 64, default: 8 }, height: { multipleOf: 8, min: 8, max: 64, default: 8 } },
    requirements: { ops: [] },
    detect: (index) => (index.entries.some((e) => e.name.startsWith(detectPrefix)) ? { confidence: "exact" } : null),
    actions: {},
  });
}

export const stubCheckpoint = () => makeSafetensors({ "stub.net.w.weight": { dtype: "F16", shape: [2, 2] } });

/** A host over fake handles; `fetch` serves `stub/vocab` unless replaced. */
export function makeHost(options: Partial<BrowserImageHostOptions> & { app?: FileSystemDirectoryHandle } = {}) {
  const app = options.app ?? fakeDirectory("genai");
  const handles = options.handles ?? memoryStore();
  const fetchFn =
    options.fetch ??
    ((async (url: string, init?: RequestInit) => {
      if (!String(url).includes("/stub/vocab/")) return new Response(null, { status: 404 });
      const body = '{"hello":1}';
      return new Response(init?.method === "HEAD" ? null : body, { headers: { "content-length": String(body.length) } });
    }) as unknown as typeof fetch);
  const host = new BrowserImageHost({ pipelines: [stubPipeline()], ...options, handles, fetch: fetchFn });
  return { host, app, handles };
}

/** Initialize answering `select-directory` with `app`. */
export async function initialized(options: Parameters<typeof makeHost>[0] = {}) {
  const made = makeHost(options);
  const events = await drive(made.host, made.host.initialize(), (r) =>
    r.kind === "select-directory" ? { kind: "select-directory", source: { kind: "handle", handle: made.app } } : { kind: "declined" },
  );
  if (terminal(events).type !== "ready") throw new Error(`initialize failed: ${JSON.stringify(terminal(events))}`);
  return made;
}
