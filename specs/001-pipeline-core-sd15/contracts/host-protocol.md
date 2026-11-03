# Contract: Image Generation Host Protocol

`@ahoge/genai/protocol`. Host-agnostic and serializable (Constitution VII): every type below is
JSON-representable, except `ImageModelSource` of kind `"handle"` (browser host only, used only as
an argument to `importModel`/`locateComponent` and in answers to input requests) and `Uint8Array`,
which JSON transports encode as base64 strings. Clients depend only on this file.

## Interface

```ts
interface ImageGenerationHost {
  describe(): Promise<HostDescription>;

  initialize(opts?: CallOptions): AsyncIterable<InitializeEvent>;     // obtain the app directory
  respond(requestId: string, answer: InputAnswer): Promise<void>;     // answer an input request

  importModel(source: ImageModelSource, opts?: CallOptions): AsyncIterable<ImportEvent>;
  locateComponent(request: LocateComponentRequest): Promise<ComponentStatus>;

  addModel(config: ImageModelConfiguration): Promise<ImageModelEntry>;
  listModels(): Promise<ImageModelEntry[]>;
  removeModel(id: string): Promise<void>;

  loadModel(id: string, options?: LoadOptions, opts?: CallOptions): AsyncIterable<LoadEvent>;
  unloadModel(id: string): Promise<void>;

  generate(request: ImageGenerationRequest, opts?: CallOptions): AsyncIterable<ImageGenerationEvent>;
}

interface CallOptions { signal?: AbortSignal }   // in-process; transports map to cancel-by-request-id
```

Every method except `describe` and `initialize` fails with `not-initialized` until an
`initialize` stream has ended with `ready`. Breaking out of an event iteration (`return()`) cancels
it. Every stream ends with exactly one terminal event (`ready`/`done`/`loaded`/`output`) or
`error`.

## Description

```ts
interface HostDescription {
  host: { id: string; name: string; version: string };            // e.g. "webnn-browser"
  initialized: boolean;
  sourceKinds: ImageModelSource["kind"][];                         // browser host: ["handle"]
  device: { available: boolean; reason?: string; dataTypes?: string[] };
  catalogs: Record<string, CatalogEntry[]>;                        // { scheduler: [...] }
  pipelines: { id: string; name: string }[];
}
interface CatalogEntry { id: string; label: string; description?: string }

type ImageModelSource =
  | { kind: "handle"; handle: FileSystemFileHandle | FileSystemDirectoryHandle }  // browser host
  | { kind: "path"; path: string }                                               // future hosts
  | { kind: "url"; url: string };                                                // future hosts
```

## Input requests

Any stream may pause with an `input-required` event. The client answers with `respond(request.id,
answer)`; the stream continues. Cancelling the stream withdraws the request.

```ts
type InputRequiredEvent = { type: "input-required"; request: InputRequest };

type InputRequest =
  | { id: string; kind: "permission"; message: string;
      target: { type: "app" } | { type: "import"; id: string; name: string } }
  | { id: string; kind: "select-directory"; message: string; purpose: "app" }
  | { id: string; kind: "confirm-download"; message: string;
      source: DefaultSource; files: { path: string; bytes?: number }[]; totalBytes?: number;
      destination: FileLocation }                                  // { type: "app", path: "downloads/models/<org>/<repo>" }
  | { id: string; kind: "select-files"; message: string;
      component: { id: string; label: string }; directory: boolean; extensions?: string[] }
  | { id: string; kind: "choose"; message: string;
      options: { id: string; label: string; description?: string }[] };   // e.g. matching pipelines

type InputAnswer =
  | { kind: "permission"; granted: true }
  | { kind: "select-directory"; source: ImageModelSource }
  | { kind: "confirm-download"; confirmed: true }
  | { kind: "select-files"; source: ImageModelSource }
  | { kind: "choose"; id: string }
  | { kind: "declined" };
```

Browser host: answering `permission` requires a user gesture, so clients call `respond` directly
from the click handler; the host calls `requestPermission` before awaiting anything else. Answers
of kind `select-*` carry `handle` sources picked by the client. A `declined` answer is handled by
the host where an alternative exists (declined download → `select-files`; declined `select-files`
→ component stays missing) and otherwise ends the stream with `declined`.

## Initialization and file locations

```ts
type InitializeEvent =
  | InputRequiredEvent        // select-directory (purpose "app") on first use; permission later
  | { type: "ready"; appDirectory: { name: string } }
  | ErrorEvent;

type FileLocation =
  | { type: "app"; path: string }                      // relative to the app directory
  | { type: "import"; id: string; path: string };      // relative to an imported file or folder
```

Paths use `/` and never start with `/`; `""` is the root (for an imported file, the file itself).
App directory layout:

```text
<app>/
├── models/<model id>.json                         # model configurations
└── downloads/models/<org>/<repo>/<path in repo>   # downloaded default-source files
```

`initialize` creates `models/` and `downloads/models/` when absent and fails with
`permission-required` if read/write access is not granted.

A source passed to `importModel` or `locateComponent`, or picked in `select-files`, becomes an
**import**: the host keeps access to it in place and gives it a host-generated id. A source that is
the same file or folder as an existing import reuses that id (replacing the host's stored access).
A source inside the app directory becomes an `app` location instead. Imports referenced by no
configuration in `models/` are forgotten when `initialize` ends with `ready` and after
`removeModel` (so abandoned imports and unused replacement picks do not accumulate). Host access
objects never leave the host.

## Importing

```ts
type ImportEvent =
  | InputRequiredEvent        // choose (several pipelines match); confirm-download per source repo;
                              // select-files when declined or no source; permission
  | { type: "progress"; stage: "read" | "download" | "verify";
      path?: string; bytes?: number; totalBytes?: number }
  | { type: "done"; result: ImportResult }
  | ErrorEvent;               // no-reader | corrupt-file | no-match | declined | download-failed | write-failed | aborted

interface ImportResult {
  source: FileLocation;              // the imported file or folder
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
  configuration?: ImageModelConfiguration;   // present when complete; name = suggestedName
}

interface ComponentLocation {
  location: FileLocation;            // file, or folder for folder-based schemes and file components
  scheme: string;                    // naming convention / layout id, e.g. "ldm-single-file", "diffusers", "vocab-merges"
}

interface DefaultSource { type: "hf"; repo: string; revision?: string }   // repo = "<org>/<repo>"

type ComponentStatus =
  | { id: string; label: string; status: "located"; location: ComponentLocation }
  | { id: string; label: string; status: "missing"; sources: { source: DefaultSource; files: string[] }[] }
  | { id: string; label: string; status: "mismatch"; location: ComponentLocation;
      missing: string[]; mismatched: { name: string; expected: TensorInfo; actual: TensorInfo }[];
      reason?: string }              // e.g. file component failed to parse
  | { id: string; label: string; status: "conflict"; locations: ComponentLocation[] };

interface TensorInfo { dataType: string; shape: number[] }
```

`importModel` examines only the given file or folder. A folder must contain `model_index.json`
(diffusers layout), otherwise `no-reader`. Steps:

1. Read metadata (tensor headers, `model_index.json`, component `config.json`s); no bulk data.
2. Each pipeline's detection runs; several matches → `choose`; none → `no-match`.
3. Each component is located in the source. A component absent there is located in
   `downloads/models/<org>/<repo>/` when its default source's files are present (`app` locations).
4. For each default source still needed, grouped by repo: the host looks up file sizes and emits
   `confirm-download`; on confirmation it writes the files to
   `downloads/models/<org>/<repo>/<path>`. A file is visible only once fully written; cancel or
   failure leaves no partial file (`download-failed`, `write-failed`).
5. A declined download, or a component with no default source → `select-files`; the picked source
   is checked against the component (`verify`). Declined → the component stays `missing`.
6. `done` with the result; `configuration` is present when `complete`.

Network requests happen only in step 4. A source with every component present makes none.

```ts
interface LocateComponentRequest {
  pipelineId: string;
  componentId: string;
  source: ImageModelSource;          // picked file or folder
}
```

`locateComponent` checks one picked source against one component (headers, or parse for file
components) and returns its status; a `located` status carries the location to put in a
configuration (e.g. replacing a model's VAE). Unknown pipeline/component → `unknown-model`.

## Model list

```ts
interface ImageModelConfiguration {
  name: string;
  pipeline: string;                                 // pipeline id
  variant?: string;
  components: Record<string, ComponentLocation>;   // every component id (incl. file components) → location
}

interface ImageModelEntry {
  id: string;                        // file stem in models/
  name: string;
  pipeline: { id: string; name: string };
  configuration: ImageModelConfiguration;
  availability: "available" | "needs-permission" | "missing-files" | "invalid";
  missingFiles?: FileLocation[];
  reason?: string;                   // for "invalid"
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
`conflict`) and writes `models/<id>.json` — the configuration plus a format version:

```json
{ "version": 1, "name": "Dreamshaper 8", "pipeline": "sd15",
  "components": {
    "unet":         { "location": { "type": "import", "id": "…", "path": "" }, "scheme": "ldm-single-file" },
    "text_encoder": { "location": { "type": "import", "id": "…", "path": "" }, "scheme": "ldm-single-file" },
    "vae":          { "location": { "type": "import", "id": "…", "path": "" }, "scheme": "ldm-vae-file" },
    "tokenizer":    { "location": { "type": "app", "path": "downloads/models/openai/clip-vit-large-patch14" },
                      "scheme": "vocab-merges" } } }
```

`listModels` reads `models/`; an unparseable file or unknown pipeline is listed as `invalid`; a
location whose import is unknown or whose file is gone makes the entry `missing-files`.
`removeModel` deletes the configuration file only, never model files.

## Loading

```ts
interface LoadOptions { precision?: string }       // override; default automatic

type LoadEvent =
  | InputRequiredEvent                             // permission for an import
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
  | "not-initialized" | "no-webnn" | "unsupported" | "no-precision"
  | "no-reader" | "corrupt-file" | "no-match" | "unsupported-variant"
  | "incomplete" | "mismatch" | "conflict"
  | "permission-required" | "declined" | "missing-files" | "unknown-model"
  | "download-failed" | "write-failed"
  | "not-loaded" | "invalid-input" | "out-of-memory" | "aborted";
```

Promise-returning methods reject with a `HostError`-shaped error.
