import type { HostError } from "./errors";

/** JSON Schema document as produced by `z.toJSONSchema` (with FieldMeta/OutputMeta keys). */
export type JsonSchema = Record<string, unknown>;

export interface CallOptions {
  /** In-process cancellation; transports map this to cancel-by-request-id. */
  signal?: AbortSignal;
}

export interface ImageGenerationHost {
  describe(): Promise<HostDescription>;

  /** Obtain the app directory. Every method but `describe` fails with `not-initialized` until `ready`. */
  initialize(opts?: CallOptions): AsyncIterable<InitializeEvent>;
  /** Answer an input request emitted on any stream. */
  respond(requestId: string, answer: InputAnswer): Promise<void>;

  importModel(source: ImageModelSource, opts?: CallOptions): AsyncIterable<ImportEvent>;
  locateComponent(request: LocateComponentRequest): Promise<ComponentStatus>;

  addModel(config: ImageModelConfiguration): Promise<ImageModelEntry>;
  listModels(): Promise<ImageModelEntry[]>;
  removeModel(id: string): Promise<void>;

  loadModel(id: string, options?: LoadOptions, opts?: CallOptions): AsyncIterable<LoadEvent>;
  unloadModel(id: string): Promise<void>;

  generate(request: ImageGenerationRequest, opts?: CallOptions): AsyncIterable<ImageGenerationEvent>;
}

// Description

export interface HostDescription {
  host: { id: string; name: string; version: string };
  initialized: boolean;
  sourceKinds: ImageModelSource["kind"][];
  device: { available: boolean; reason?: string; dataTypes?: string[] };
  catalogs: Record<string, CatalogEntry[]>;
  pipelines: { id: string; name: string }[];
}

export interface CatalogEntry {
  id: string;
  label: string;
  description?: string;
}

export type ImageModelSource =
  | { kind: "handle"; handle: FileSystemFileHandle | FileSystemDirectoryHandle }
  | { kind: "path"; path: string }
  | { kind: "url"; url: string };

// Input requests

export type InputRequiredEvent = { type: "input-required"; request: InputRequest };

export type InputRequest =
  | {
      id: string;
      kind: "permission";
      message: string;
      target: { type: "app" } | { type: "import"; id: string; name: string };
    }
  | { id: string; kind: "select-directory"; message: string; purpose: "app" }
  | {
      id: string;
      kind: "confirm-download";
      message: string;
      source: DefaultSource;
      files: { path: string; bytes?: number }[];
      totalBytes?: number;
      destination: FileLocation;
    }
  | {
      id: string;
      kind: "select-files";
      message: string;
      component: { id: string; label: string };
      directory: boolean;
      extensions?: string[];
    }
  | {
      id: string;
      kind: "choose";
      message: string;
      options: { id: string; label: string; description?: string }[];
    };

/** Distributes over the union, so each request kind keeps its own fields. */
export type InputRequestBody = InputRequest extends infer R ? (R extends InputRequest ? Omit<R, "id"> : never) : never;

export type InputAnswer =
  | { kind: "permission"; granted: true }
  | { kind: "select-directory"; source: ImageModelSource }
  | { kind: "confirm-download"; confirmed: true }
  | { kind: "select-files"; source: ImageModelSource }
  | { kind: "choose"; id: string }
  | { kind: "declined" };

// Initialization and file locations

export type InitializeEvent = InputRequiredEvent | { type: "ready"; appDirectory: { name: string } } | ErrorEvent;

/** Paths use `/`, never start with `/`; `""` is the root (for an imported file, the file itself). */
export type FileLocation = { type: "app"; path: string } | { type: "import"; id: string; path: string };

// Importing

export type ImportEvent =
  | InputRequiredEvent
  | {
      type: "progress";
      stage: "read" | "download" | "verify";
      path?: string;
      bytes?: number;
      totalBytes?: number;
    }
  | { type: "done"; result: ImportResult }
  | ErrorEvent;

export interface ImportResult {
  source: FileLocation;
  pipeline: { id: string; name: string };
  variant?: { id: string; supported: boolean; reason?: string };
  components: ComponentStatus[];
  /** All components located, no mismatch/conflict, variant supported. */
  complete: boolean;
  compatibility: {
    ok: boolean;
    missingOps: string[];
    /** Reachable compute data types on this device. */
    precisions: string[];
  };
  suggestedName: string;
  /** Present when complete; name = suggestedName. */
  configuration?: ImageModelConfiguration;
}

export interface ComponentLocation {
  /** File, or folder for folder-based schemes and file components. */
  location: FileLocation;
  /** Naming convention / layout id, e.g. "ldm-single-file", "diffusers", "vocab-merges". */
  scheme: string;
}

/** `repo` = "<org>/<repo>". */
export interface DefaultSource {
  type: "hf";
  repo: string;
  revision?: string;
}

export interface TensorInfo {
  dataType: string;
  shape: number[];
}

export type ComponentStatus =
  | { id: string; label: string; status: "located"; location: ComponentLocation }
  | { id: string; label: string; status: "missing"; sources: { source: DefaultSource; files: string[] }[] }
  | {
      id: string;
      label: string;
      status: "mismatch";
      location: ComponentLocation;
      missing: string[];
      mismatched: { name: string; expected: TensorInfo; actual: TensorInfo }[];
      reason?: string;
    }
  | { id: string; label: string; status: "conflict"; locations: ComponentLocation[] };

export interface LocateComponentRequest {
  pipelineId: string;
  componentId: string;
  source: ImageModelSource;
}

// Model list

export interface ImageModelConfiguration {
  name: string;
  pipeline: string;
  variant?: string;
  /** Every component id (incl. file components) → location. */
  components: Record<string, ComponentLocation>;
}

export interface ImageModelEntry {
  /** File stem in `models/`. */
  id: string;
  name: string;
  pipeline: { id: string; name: string };
  configuration: ImageModelConfiguration;
  availability: "available" | "needs-permission" | "missing-files" | "invalid";
  missingFiles?: FileLocation[];
  /** For "invalid". */
  reason?: string;
  actions: ActionDescriptor[];
  loaded: boolean;
}

export interface ActionDescriptor {
  name: string;
  task?: string;
  label: string;
  input: JsonSchema;
  output: JsonSchema;
}

// Loading

export interface LoadOptions {
  /** Precision override; default automatic. */
  precision?: string;
}

export type LoadEvent =
  | InputRequiredEvent
  | {
      type: "progress";
      stage: "check" | "read" | "convert" | "build";
      component?: string;
      done: number;
      total: number;
      /** Set on the "check" event: component id → compute data type. */
      precision?: Record<string, string>;
    }
  | { type: "loaded"; model: LoadedImageModel }
  | ErrorEvent;

export interface LoadedImageModel {
  id: string;
  precision: Record<string, string>;
  shape?: { width: number; height: number; frames?: number };
}

// Generation

export interface ImageGenerationRequest {
  modelId: string;
  action: string;
  input: Record<string, unknown>;
}

export type ImageGenerationEvent =
  | {
      type: "progress";
      stage: "validate" | "rebuild" | "encode" | "denoise" | "decode";
      step?: number;
      total?: number;
    }
  | { type: "warning"; code: string; message: string; details?: Record<string, unknown> }
  | { type: "output"; output: Record<string, unknown> }
  | ErrorEvent;

export interface ImageOutput {
  mimeType: "image/png";
  width: number;
  height: number;
  data: Uint8Array;
}

export type ErrorEvent = {
  type: "error";
  error: { code: HostError["code"]; message: string; details?: Record<string, unknown> };
};
