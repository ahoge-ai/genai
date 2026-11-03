import {
  decodeWire,
  encodeWire,
  WireError,
  type ComponentLocation,
  type ComponentStatus,
  type HostDescription,
  type ImageGenerationEvent,
  type ImageGenerationRequest,
  type ImageModelConfiguration,
  type ImageModelEntry,
  type ImportEvent,
  type InitializeEvent,
  type InputAnswer,
  type LoadEvent,
  type LoadOptions,
  type LocateComponentRequest,
} from "../../../src/protocol";

const roundTrip = (value: unknown) => decodeWire(JSON.parse(JSON.stringify(encodeWire(value))));

const file: ComponentLocation = { location: { type: "import", id: "a1", path: "" }, scheme: "ldm-single-file" };
const folder: ComponentLocation = {
  location: { type: "app", path: "downloads/models/openai/clip-vit-large-patch14" },
  scheme: "vocab-merges",
};

const description: HostDescription = {
  host: { id: "node", name: "Node", version: "1" },
  initialized: true,
  sourceKinds: ["path", "url"],
  device: { available: true, dataTypes: ["float16", "float32"] },
  catalogs: { scheduler: [{ id: "euler", label: "Euler", description: "first order" }] },
  pipelines: [{ id: "sd15", name: "Stable Diffusion 1.5" }],
};

const initializeEvents: InitializeEvent[] = [
  { type: "input-required", request: { id: "r1", kind: "select-directory", message: "Choose", purpose: "app" } },
  { type: "input-required", request: { id: "r2", kind: "permission", message: "Grant", target: { type: "app" } } },
  { type: "ready", appDirectory: { name: "genai" } },
];

const components: ComponentStatus[] = [
  { id: "unet", label: "UNet", status: "located", location: file },
  {
    id: "tokenizer",
    label: "Tokenizer",
    status: "missing",
    sources: [{ source: { type: "hf", repo: "openai/clip-vit-large-patch14" }, files: ["vocab.json", "merges.txt"] }],
  },
  {
    id: "te",
    label: "Text encoder",
    status: "mismatch",
    location: file,
    missing: ["a"],
    mismatched: [{ name: "b", expected: { dataType: "float16", shape: [1] }, actual: { dataType: "float32", shape: [2] } }],
    reason: "parse failed",
  },
  { id: "x", label: "X", status: "conflict", locations: [file, folder] },
];

const config: ImageModelConfiguration = { name: "sd15", pipeline: "sd15", components: { unet: file, tokenizer: folder } };

const importEvents: ImportEvent[] = [
  { type: "progress", stage: "read" },
  {
    type: "input-required",
    request: {
      id: "r3",
      kind: "choose",
      message: "Which pipeline?",
      options: [{ id: "sd15", label: "Stable Diffusion 1.5", description: "likely" }],
    },
  },
  {
    type: "input-required",
    request: {
      id: "r4",
      kind: "confirm-download",
      message: "Download?",
      source: { type: "hf", repo: "openai/clip-vit-large-patch14", revision: "main" },
      files: [{ path: "vocab.json", bytes: 10 }],
      totalBytes: 10,
      destination: { type: "app", path: "downloads/models/openai/clip-vit-large-patch14" },
    },
  },
  {
    type: "input-required",
    request: {
      id: "r5",
      kind: "select-files",
      message: "Pick",
      component: { id: "vae", label: "VAE" },
      directory: false,
      extensions: [".safetensors"],
    },
  },
  { type: "progress", stage: "download", path: "vocab.json", bytes: 5, totalBytes: 10 },
  {
    type: "done",
    result: {
      source: file.location,
      pipeline: { id: "sd15", name: "Stable Diffusion 1.5" },
      variant: { id: "inpainting", supported: false, reason: "9-channel UNet" },
      components,
      complete: false,
      compatibility: { ok: true, missingOps: [], precisions: ["float16"] },
      suggestedName: "sd15",
      configuration: config,
    },
  },
  { type: "error", error: { code: "declined", message: "declined" } },
];

const answers: InputAnswer[] = [
  { kind: "permission", granted: true },
  { kind: "select-directory", source: { kind: "path", path: "/data/genai" } },
  { kind: "confirm-download", confirmed: true },
  { kind: "select-files", source: { kind: "path", path: "/models/vae.safetensors" } },
  { kind: "choose", id: "sd15" },
  { kind: "declined" },
];

const locate: LocateComponentRequest = {
  pipelineId: "sd15",
  componentId: "vae",
  source: { kind: "path", path: "/models/vae.safetensors" },
};

const entry: ImageModelEntry = {
  id: "sd15",
  name: "sd15",
  pipeline: { id: "sd15", name: "Stable Diffusion 1.5" },
  configuration: config,
  availability: "missing-files",
  missingFiles: [file.location],
  reason: undefined,
  actions: [{ name: "txt2img", task: "txt2img", label: "Text to image", input: { type: "object" }, output: { kind: "image" } }],
  loaded: false,
};
const invalid: ImageModelEntry = { ...entry, id: "broken", availability: "invalid", reason: "unknown pipeline", missingFiles: undefined };

const loadOptions: LoadOptions = { precision: "float32" };
const loadEvents: LoadEvent[] = [
  {
    type: "input-required",
    request: { id: "r6", kind: "permission", message: "Grant", target: { type: "import", id: "a1", name: "dreamshaper.safetensors" } },
  },
  { type: "progress", stage: "check", done: 1, total: 1, precision: { unet: "float16", vae: "float32" } },
  { type: "progress", stage: "read", component: "unet", done: 10, total: 100 },
  { type: "loaded", model: { id: "m1", precision: { unet: "float16" }, shape: { width: 512, height: 512 } } },
];
const generateRequest: ImageGenerationRequest = { modelId: "m1", action: "txt2img", input: { prompt: "fox", seed: 42, width: 512 } };
const generateEvents: ImageGenerationEvent[] = [
  { type: "progress", stage: "denoise", step: 3, total: 25 },
  { type: "warning", code: "prompt-truncated", message: "truncated", details: { field: "prompt", tokens: 90, limit: 77 } },
  { type: "output", output: { image: { mimeType: "image/png", width: 2, height: 1, data: new Uint8Array([137, 80, 78, 71, 0, 255]) } } },
  { type: "error", error: { code: "out-of-memory", message: "oom", details: { component: "unet", suggestedPrecision: "float16" } } },
];

/** `encodeWire` drops `undefined` fields, as JSON does. */
const withoutUndefined = (value: unknown) => JSON.parse(JSON.stringify(value));

describe("protocol JSON round-trip", () => {
  it.each([
    ["describe → HostDescription", description],
    ["initialize → events", initializeEvents],
    ["respond ← answers", answers],
    ["importModel ← source", { kind: "path", path: "/models/sd15.safetensors" }],
    ["importModel → events", importEvents],
    ["locateComponent ← request", locate],
    ["locateComponent → status", components],
    ["addModel ← configuration", config],
    ["addModel/listModels → entries", [entry, invalid]],
    ["loadModel ← options", loadOptions],
    ["loadModel → events", loadEvents],
    ["generate ← request", generateRequest],
  ])("%s", (_, value) => {
    expect(roundTrip(value)).toEqual(withoutUndefined(value));
  });

  it("generate → events (binary output)", () => {
    expect(roundTrip(generateEvents)).toEqual(generateEvents);
  });

  it("encodes binary payloads as base64", () => {
    const json = JSON.stringify(encodeWire({ data: new Uint8Array([1, 2, 3]) }));
    expect(json).toBe('{"data":{"$bytes":"AQID"}}');
  });

  it("rejects browser file handles", () => {
    expect(() => encodeWire({ source: { kind: "handle", handle: {} } })).toThrow(WireError);
  });
});
