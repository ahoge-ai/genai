import type { z } from "zod";
import type { BuildEnv, Component, FileComponent, TensorSpec } from "../core/component";
import type { Rng } from "../core/runtime/rng";
import type { SourceIndex } from "../core/weights/readers/types";
import type { SchedulerInstance } from "./schedulers";
import { schedulerCatalog } from "./schedulers";

export { defineComponent, defineFileComponent } from "../core/component";
export type { BuildEnv, Component, ComponentSource, FileComponent, TensorSpec } from "../core/component";

export interface Range {
  multipleOf: number;
  min: number;
  max: number;
  default: number;
}

export interface ShapeConstraint {
  width: Range;
  height: Range;
  frames?: Range;
}

export type PredictionType = "epsilon" | "v_prediction" | "flow";

export interface DetectResult {
  variant?: { id: string; supported: boolean; reason?: string };
  /** Informational; every match is returned to the client. */
  confidence: "exact" | "likely";
}

export interface ActionContext {
  /** Rebuild shape-dependent components if `shape` differs from the current one. */
  ensureShape(shape: BuildEnv["shape"]): Promise<void>;
  dispatch(componentId: string, inputs: Record<string, MLTensor>): Promise<Record<string, MLTensor>>;
  tensor(spec: TensorSpec, data?: ArrayBufferView): Promise<MLTensor>;
  read(tensor: MLTensor): Promise<ArrayBuffer>;
  computeType(componentId: string): MLOperandDataType;
  /** Parsed value of a file component, read from disk at `loadModel`. */
  file<T>(componentId: string): T;
  scheduler(id: string, steps: number): SchedulerInstance;
  rng(seed: number): Rng;
  encodePng(rgba: Uint8ClampedArray, width: number, height: number): Promise<Uint8Array<ArrayBuffer>>;
  progress(event: { stage: "rebuild" | "encode" | "denoise" | "decode"; step?: number; total?: number }): void;
  warn(code: string, message: string, details?: Record<string, unknown>): void;
  signal: AbortSignal;
}

export interface Action<In extends z.ZodObject = z.ZodObject, Out extends z.ZodObject = z.ZodObject> {
  label: string;
  task?: string;
  input: In;
  output: Out;
  run(ctx: ActionContext, input: z.output<In>): Promise<z.input<Out>>;
}

export function defineAction<In extends z.ZodObject, Out extends z.ZodObject>(action: Action<In, Out>): Action<In, Out> {
  return action;
}

export interface ImagePipelineDefinition {
  id: string;
  name: string;
  components: Component[];
  /** Non-graph components made of plain files (e.g. tokenizer), part of every configuration. */
  files?: FileComponent[];
  shape: ShapeConstraint;
  requirements: { ops: string[] };
  predictionType?: PredictionType;
  schedulers?: { compatible: string[]; default: string };
  /** Accepted `model_index.json` `_class_name` values for diffusers folders. */
  diffusersClassNames?: string[];
  /** null = not this pipeline. Reads metadata only. */
  detect(index: SourceIndex): DetectResult | null;
  actions: Record<string, Action>;
}

export interface ImagePipeline extends ImagePipelineDefinition {
  readonly modality: "image";
}

export function defineImagePipeline(def: ImagePipelineDefinition): ImagePipeline {
  const ids = new Set<string>();
  for (const c of [...def.components, ...(def.files ?? [])]) {
    if (ids.has(c.id)) throw new TypeError(`Pipeline "${def.id}": duplicate component id "${c.id}"`);
    ids.add(c.id);
  }
  if (def.schedulers) {
    const { compatible, default: fallback } = def.schedulers;
    if (!compatible.includes(fallback)) {
      throw new TypeError(`Pipeline "${def.id}": default scheduler "${fallback}" is not in compatible`);
    }
    for (const id of compatible) {
      const scheduler = schedulerCatalog.find((s) => s.id === id);
      if (!scheduler) throw new TypeError(`Pipeline "${def.id}": unknown scheduler "${id}"`);
      if (def.predictionType && !scheduler.supports.predictionType.includes(def.predictionType)) {
        throw new TypeError(`Pipeline "${def.id}": scheduler "${id}" does not support ${def.predictionType}`);
      }
    }
  }
  return { ...def, modality: "image" };
}

/** All ops a pipeline needs: its declared requirements plus every component's ops. */
export function pipelineOps(pipeline: ImagePipeline): string[] {
  return [...new Set([...pipeline.requirements.ops, ...pipeline.components.flatMap((c) => c.ops)])];
}

export function defaultShape(pipeline: ImagePipeline): BuildEnv["shape"] {
  const { width, height, frames } = pipeline.shape;
  return { width: width.default, height: height.default, ...(frames ? { frames: frames.default } : {}) };
}

/** Graph and file components, in configuration order. */
export function allComponents(pipeline: ImagePipeline): (Component | FileComponent)[] {
  return [...pipeline.components, ...(pipeline.files ?? [])];
}
