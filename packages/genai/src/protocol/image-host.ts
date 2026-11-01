import type { HostError } from "./errors";

/** JSON Schema document as produced by `z.toJSONSchema` (with FieldMeta/OutputMeta keys). */
export type JsonSchema = Record<string, unknown>;

export interface CallOptions {
  /** In-process cancellation; transports map this to cancel-by-request-id. */
  signal?: AbortSignal;
}

export interface ImageGenerationHost {
  describe(): Promise<HostDescription>;

  discover(
    source: ImageModelSource | ImageModelSource[],
    opts?: CallOptions,
  ): Promise<DiscoveredImageModel[]>;
  download(request: DownloadRequest, opts?: CallOptions): AsyncIterable<DownloadEvent>;

  addModel(config: ImageModelConfiguration): Promise<ImageModelEntry>;
  listModels(): Promise<ImageModelEntry[]>;
  removeModel(id: string): Promise<void>;
  /** Present iff `describe().capabilities.authorize`; call from a direct user action. */
  authorize?(id: string): Promise<void>;

  loadModel(id: string, options?: LoadOptions, opts?: CallOptions): AsyncIterable<LoadEvent>;
  unloadModel(id: string): Promise<void>;

  generate(request: ImageGenerationRequest, opts?: CallOptions): AsyncIterable<ImageGenerationEvent>;
}

// Description

export interface HostDescription {
  host: { id: string; name: string; version: string };
  sourceKinds: ImageModelSource["kind"][];
  device: { available: boolean; reason?: string; dataTypes?: string[] };
  catalogs: Record<string, CatalogEntry[]>;
  capabilities: { authorize: boolean };
  pipelines: { id: string; name: string }[];
}

export interface CatalogEntry {
  id: string;
  label: string;
  description?: string;
}

// Sources and discovery

export type ImageModelSource =
  | { kind: "handle"; handle: FileSystemFileHandle | FileSystemDirectoryHandle }
  | { kind: "path"; path: string }
  | { kind: "url"; url: string };

export interface ComponentLocation {
  source: ImageModelSource;
  /** Relative path within a folder source. */
  path?: string;
  /** Naming convention id, e.g. "ldm-single-file", "diffusers". */
  scheme: string;
}

export interface TensorInfo {
  dataType: string;
  shape: number[];
}

export interface DiscoveredImageModel {
  pipeline: { id: string; name: string };
  variant?: { id: string; supported: boolean; reason?: string };
  components: ComponentStatus[];
  /** All components located, no mismatch/conflict, variant supported. */
  complete: boolean;
  compatibility: {
    ok: boolean;
    missingOps: string[];
    precisions: string[];
  };
  suggestedName: string;
}

export type ComponentStatus =
  | { id: string; label: string; status: "located"; location: ComponentLocation }
  | { id: string; label: string; status: "missing"; downloads: DownloadOption[] }
  | {
      id: string;
      label: string;
      status: "mismatch";
      location: ComponentLocation;
      missing: string[];
      mismatched: { name: string; expected: TensorInfo; actual: TensorInfo }[];
    }
  | { id: string; label: string; status: "conflict"; locations: ComponentLocation[] };

export interface DownloadOption {
  id: string;
  label: string;
  /** `path` is the relative destination within the download folder. */
  files: { url: string; path: string; bytes?: number }[];
  totalBytes?: number;
}

// Downloads

export interface DownloadRequest {
  option: DownloadOption;
  destination: ImageModelSource;
}

export type DownloadEvent =
  | { type: "progress"; path: string; bytes: number; totalBytes?: number }
  | { type: "done"; locations: ComponentLocation[] }
  | ErrorEvent;

// Model list

export interface ImageModelConfiguration {
  name: string;
  pipelineId: string;
  variant?: string;
  components: Record<string, ComponentLocation>;
}

export interface ImageModelEntry {
  id: string;
  name: string;
  pipeline: { id: string; name: string };
  configuration: ImageModelConfiguration;
  availability: "available" | "needs-permission" | "missing-files";
  missingFiles?: string[];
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
