# Contract: Image Generation Host Protocol

`@ahoge/genai/protocol`. Host-agnostic and serializable (Constitution VII): every type below is
JSON-representable, except `ImageModelSource` of kind `"handle"` (browser host only) and
`Uint8Array`, which JSON transports encode as base64 strings. Clients depend only on this file.

## Interface

```ts
interface ImageGenerationHost {
  describe(): Promise<HostDescription>;

  discover(source: ImageModelSource | ImageModelSource[], opts?: CallOptions): Promise<DiscoveredImageModel[]>;
  download(request: DownloadRequest, opts?: CallOptions): AsyncIterable<DownloadEvent>;

  addModel(config: ImageModelConfiguration): Promise<ImageModelEntry>;
  listModels(): Promise<ImageModelEntry[]>;
  removeModel(id: string): Promise<void>;
  authorize?(id: string): Promise<void>;          // present iff describe().capabilities.authorize

  loadModel(id: string, options?: LoadOptions, opts?: CallOptions): AsyncIterable<LoadEvent>;
  unloadModel(id: string): Promise<void>;

  generate(request: ImageGenerationRequest, opts?: CallOptions): AsyncIterable<ImageGenerationEvent>;
}

interface CallOptions { signal?: AbortSignal }   // in-process; transports map to cancel-by-request-id
```

`discover` reads metadata only (headers, index files) and makes no network requests; download
sizes come from pipeline-declared sources. It is not a long-running operation, but it is
cancellable because large folders mean many header reads. Breaking out of an event iteration (`return()`) also cancels. Every stream ends with exactly one
terminal event (`done`/`loaded`/`output`) or `error`.

## Description

```ts
interface HostDescription {
  host: { id: string; name: string; version: string };            // e.g. "webnn-browser"
  sourceKinds: ImageModelSource["kind"][];                         // browser host: ["handle"]
  device: { available: boolean; reason?: string; dataTypes?: string[] };
  catalogs: Record<string, CatalogEntry[]>;                        // { scheduler: [...] }
  capabilities: { authorize: boolean };                            // re-grant access to model files
  pipelines: { id: string; name: string }[];
}
interface CatalogEntry { id: string; label: string; description?: string }
```

## Sources and discovery

```ts
type ImageModelSource =
  | { kind: "handle"; handle: FileSystemFileHandle | FileSystemDirectoryHandle }  // browser host
  | { kind: "path"; path: string }                                               // future hosts
  | { kind: "url"; url: string };                                                // future hosts

interface ComponentLocation {
  source: ImageModelSource;          // file, or folder + relative path
  path?: string;                     // relative path within a folder source
  scheme: string;                    // naming convention id, e.g. "ldm-single-file", "diffusers"
}

interface DiscoveredImageModel {
  pipeline: { id: string; name: string };
  variant?: { id: string; supported: boolean; reason?: string };
  components: ComponentStatus[];
  complete: boolean;                 // all components located, no mismatch/conflict, variant supported
  compatibility: {
    ok: boolean;
    missingOps: string[];
    precisions: string[];            // reachable compute data types on this device
  };
  suggestedName: string;
}

type ComponentStatus =
  | { id: string; label: string; status: "located"; location: ComponentLocation }
  | { id: string; label: string; status: "missing"; downloads: DownloadOption[] }
  | { id: string; label: string; status: "mismatch"; location: ComponentLocation;
      missing: string[]; mismatched: { name: string; expected: TensorInfo; actual: TensorInfo }[] }
  | { id: string; label: string; status: "conflict"; locations: ComponentLocation[] };

interface DownloadOption {
  id: string;                        // e.g. "hf:stable-diffusion-v1-5/fp16"
  label: string;
  files: { url: string; path: string; bytes?: number }[];   // path = relative destination
  totalBytes?: number;
}
interface TensorInfo { dataType: string; shape: number[] }
```

`discover` with several sources (e.g. a UNet file plus a VAE file) treats them as one candidate
set. To check existing files against a missing component, call `discover` with the original
source(s) plus the new file(s).

## Downloads

```ts
interface DownloadRequest {
  option: DownloadOption;
  destination: ImageModelSource;     // folder; browser host: directory handle
}

type DownloadEvent =
  | { type: "progress"; path: string; bytes: number; totalBytes?: number }
  | { type: "done"; locations: ComponentLocation[] }
  | ErrorEvent;
```

A destination without write permission fails before any request with `permission-required`
(`details.path`). Files are written at `option.files[].path` under `destination` (diffusers layout, including
`model_index.json` / `config.json` when the option lists them). A file is only visible once fully
written; cancel/failure leaves no partial file.

## Model list

```ts
interface ImageModelConfiguration {
  name: string;
  pipelineId: string;
  variant?: string;
  components: Record<string, ComponentLocation>;   // every component id → location
}

interface ImageModelEntry {
  id: string;
  name: string;
  pipeline: { id: string; name: string };
  configuration: ImageModelConfiguration;
  availability: "available" | "needs-permission" | "missing-files";
  missingFiles?: string[];
  actions: ActionDescriptor[];
  loaded: boolean;
}

interface ActionDescriptor {
  name: string;                      // e.g. "txt2img"
  task?: string;                     // task contract id
  label: string;
  input: JsonSchema;                 // z.toJSONSchema output, includes FieldMeta
  output: JsonSchema;                // includes OutputMeta
}
```

`addModel` rejects incomplete or unverifiable configurations (`incomplete`, `mismatch`,
`conflict`). Entries persist across sessions (browser host: IndexedDB).

## Loading

```ts
interface LoadOptions { precision?: string }       // override; default automatic

type LoadEvent =
  | { type: "progress"; stage: "check" | "read" | "convert" | "build";
      component?: string; done: number; total: number;
      precision?: Record<string, string> }        // set on the "check" event: component → compute type
  | { type: "loaded"; model: LoadedImageModel }
  | ErrorEvent;

interface LoadedImageModel {
  id: string;
  precision: Record<string, string>;               // component id → compute data type
  shape?: { width: number; height: number; frames?: number };   // currently built, if any
}
```

## Generation

```ts
interface ImageGenerationRequest {
  modelId: string;
  action: string;
  input: Record<string, unknown>;    // validated against the action's input schema
}

type ImageGenerationEvent =
  | { type: "progress"; stage: "validate" | "rebuild" | "encode" | "denoise" | "decode";
      step?: number; total?: number }
  | { type: "warning"; code: string; message: string; details?: Record<string, unknown> }
  | { type: "output"; output: Record<string, unknown> }   // conforms to action output schema
  | ErrorEvent;

// warning codes: "prompt-truncated" (details: { field, tokens, limit }). Warnings are non-terminal.

// txt2img output: { image: { mimeType: "image/png"; width: number; height: number; data: Uint8Array } }
```

## Errors

```ts
type ErrorEvent = { type: "error"; error: HostError };
interface HostError { code: ErrorCode; message: string; details?: Record<string, unknown> }
// out-of-memory details: { component?: string; suggestedPrecision?: string }

type ErrorCode =
  | "no-webnn" | "unsupported" | "no-precision"
  | "no-reader" | "corrupt-file" | "no-match" | "unsupported-variant"
  | "incomplete" | "mismatch" | "conflict"
  | "permission-required" | "missing-files" | "unknown-model"
  | "download-failed" | "write-failed"
  | "not-loaded" | "invalid-input" | "out-of-memory" | "aborted";
```

Promise-returning methods reject with a `HostError`-shaped error.

## Re-authorization

Some hosts need the user to re-grant access to model files (browser host: file permissions after
a reload). Such hosts set `capabilities.authorize: true` and implement `authorize(id)`; clients
call it from a direct user action (browser hosts need a user gesture) for entries with
`availability: "needs-permission"`. Hosts without the concept omit the method.
