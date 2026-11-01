import {
  decodeWire,
  encodeWire,
  WireError,
  type ComponentLocation,
  type DiscoveredImageModel,
  type DownloadEvent,
  type DownloadRequest,
  type HostDescription,
  type ImageGenerationEvent,
  type ImageGenerationRequest,
  type ImageModelConfiguration,
  type ImageModelEntry,
  type LoadEvent,
  type LoadOptions,
} from "../../../src/protocol";

const roundTrip = (value: unknown) => decodeWire(JSON.parse(JSON.stringify(encodeWire(value))));

const file: ComponentLocation = { source: { kind: "path", path: "/models/sd15.safetensors" }, scheme: "ldm-single-file" };
const folder: ComponentLocation = { source: { kind: "url", url: "https://example.test/sd15" }, path: "vae", scheme: "diffusers" };

const description: HostDescription = {
  host: { id: "node", name: "Node", version: "1" },
  sourceKinds: ["path", "url"],
  device: { available: true, dataTypes: ["float16", "float32"] },
  catalogs: { scheduler: [{ id: "euler", label: "Euler", description: "first order" }] },
  capabilities: { authorize: false },
  pipelines: [{ id: "sd15", name: "Stable Diffusion 1.5" }],
};

const discovered: DiscoveredImageModel = {
  pipeline: { id: "sd15", name: "Stable Diffusion 1.5" },
  variant: { id: "inpainting", supported: false, reason: "9-channel UNet" },
  components: [
    { id: "unet", label: "UNet", status: "located", location: file },
    { id: "vae", label: "VAE", status: "missing", downloads: [{ id: "hf", label: "HF", files: [{ url: "https://x/y", path: "vae/a.safetensors", bytes: 10 }], totalBytes: 10 }] },
    { id: "te", label: "Text encoder", status: "mismatch", location: file, missing: ["a"], mismatched: [{ name: "b", expected: { dataType: "float16", shape: [1] }, actual: { dataType: "float32", shape: [2] } }] },
    { id: "x", label: "X", status: "conflict", locations: [file, folder] },
  ],
  complete: false,
  compatibility: { ok: true, missingOps: [], precisions: ["float16"] },
  suggestedName: "sd15",
};

const config: ImageModelConfiguration = { name: "sd15", pipelineId: "sd15", components: { unet: file, vae: folder } };
const entry: ImageModelEntry = {
  id: "m1",
  name: "sd15",
  pipeline: { id: "sd15", name: "Stable Diffusion 1.5" },
  configuration: config,
  availability: "needs-permission",
  missingFiles: ["vae/a.safetensors"],
  actions: [{ name: "txt2img", task: "txt2img", label: "Text to image", input: { type: "object" }, output: { kind: "image" } }],
  loaded: false,
};

const downloadRequest: DownloadRequest = {
  option: { id: "hf", label: "HF", files: [{ url: "https://x/y", path: "vae/a.safetensors", bytes: 10 }], totalBytes: 10 },
  destination: { kind: "path", path: "/dl" },
};
const downloadEvents: DownloadEvent[] = [
  { type: "progress", path: "vae/a.safetensors", bytes: 5, totalBytes: 10 },
  { type: "done", locations: [folder] },
  { type: "error", error: { code: "write-failed", message: "disk full", details: { path: "vae/a.safetensors" } } },
];
const loadOptions: LoadOptions = { precision: "float32" };
const loadEvents: LoadEvent[] = [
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

describe("protocol JSON round-trip", () => {
  it.each([
    ["describe → HostDescription", description],
    ["discover ← sources", [file.source, folder.source]],
    ["discover → DiscoveredImageModel[]", [discovered]],
    ["download ← DownloadRequest", downloadRequest],
    ["download → events", downloadEvents],
    ["addModel ← configuration", config],
    ["addModel/listModels → entries", [entry]],
    ["loadModel ← options", loadOptions],
    ["loadModel → events", loadEvents],
    ["generate ← request", generateRequest],
    ["generate → events", generateEvents],
  ])("%s", (_, value) => {
    expect(roundTrip(value)).toEqual(value);
  });

  it("encodes binary payloads as base64", () => {
    const json = JSON.stringify(encodeWire({ data: new Uint8Array([1, 2, 3]) }));
    expect(json).toBe('{"data":{"$bytes":"AQID"}}');
  });

  it("rejects browser file handles", () => {
    expect(() => encodeWire({ source: { kind: "handle", handle: {} } })).toThrow(WireError);
  });
});
