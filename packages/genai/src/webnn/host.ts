import {
  HostError,
  toActionSchema,
  type ActionDescriptor,
  type CallOptions,
  type ComponentStatus,
  type DiscoveredImageModel,
  type DownloadEvent,
  type DownloadRequest,
  type ErrorEvent,
  type HostDescription,
  type ImageGenerationEvent,
  type ImageGenerationHost,
  type ImageGenerationRequest,
  type ImageModelConfiguration,
  type ImageModelEntry,
  type ImageModelSource,
  type LoadEvent,
  type LoadOptions,
} from "../protocol";
import type { BuildEnv, Component, TensorSpec } from "./core/component";
import { encodePng } from "./core/runtime/png";
import { Rng } from "./core/runtime/rng";
import { throwIfAborted } from "./core/runtime/scheduling";
import { eventStream } from "./core/runtime/stream";
import { createContext, missingOps, opDataTypes, webnnAvailable, type OpDataTypes } from "./core/webnn/context";
import { resolveCoverage, type ResolvedComponent } from "./core/weights/coverage";
import { canConvert } from "./core/weights/convert";
import { buildComponent, type BuiltComponent } from "./core/weights/loader";
import { resolvePrecision, supportedFloatTypes } from "./core/weights/precision";
import { indexSources, type SourceIndex, type TensorEntry } from "./core/weights/readers";
import { defaultShape, pipelineOps, type ActionContext, type ImagePipeline } from "./image/pipeline";
import { imagePipelines } from "./image/registry";
import { getScheduler, schedulerCatalog, sdNoiseSchedule } from "./image/schedulers";
import { MemoryModelStore, type ModelStore, type StoredModel } from "./store";

export interface BrowserImageHostOptions {
  pipelines?: ImagePipeline[];
  store?: ModelStore;
  /** Dev-only: pretend the device lacks this op (quickstart scenario 1b). */
  stubMissingOp?: string;
}

interface LoadedModel {
  stored: StoredModel;
  pipeline: ImagePipeline;
  context: MLContext;
  precision: Map<string, MLOperandDataType>;
  resolved: Map<string, ResolvedComponent>;
  built: Map<string, BuiltComponent>;
  shape: BuildEnv["shape"];
  /** Serializes generations on this model. */
  queue: Promise<unknown>;
  running?: AbortController;
}

const VERSION = "0.0.0";

export class BrowserImageHost implements ImageGenerationHost {
  private readonly pipelines: ImagePipeline[];
  private readonly store: ModelStore;
  private readonly assets = new Map<string, unknown>();
  private readonly loaded = new Map<string, LoadedModel>();
  private context?: Promise<MLContext>;

  private constructor(private readonly options: BrowserImageHostOptions) {
    this.pipelines = options.pipelines ?? imagePipelines;
    this.store = options.store ?? new MemoryModelStore();
  }

  /** Creates the host and fetches every pipeline's bundled assets, so no later call hits the network. */
  static async create(options: BrowserImageHostOptions = {}): Promise<BrowserImageHost> {
    const host = new BrowserImageHost(options);
    for (const pipeline of host.pipelines) {
      for (const [name, load] of Object.entries(pipeline.assets ?? {})) {
        host.assets.set(`${pipeline.id}/${name}`, await load());
      }
    }
    return host;
  }

  async describe(): Promise<HostDescription> {
    const ops = await this.opsOrUndefined();
    const dataTypes = ops ? [...new Set(Object.values(ops).flat())].filter((t) => t.startsWith("float")) : undefined;
    return {
      host: { id: "webnn-browser", name: "WebNN (browser)", version: VERSION },
      sourceKinds: ["handle"],
      device: webnnAvailable()
        ? { available: true, dataTypes }
        : { available: false, reason: "This browser does not support WebNN (navigator.ml is unavailable)." },
      catalogs: {
        scheduler: schedulerCatalog.map(({ id, label, description }) => ({ id, label, description })),
      },
      capabilities: { authorize: false },
      pipelines: this.pipelines.map(({ id, name }) => ({ id, name })),
    };
  }

  async discover(source: ImageModelSource | ImageModelSource[], opts: CallOptions = {}): Promise<DiscoveredImageModel[]> {
    const sources = Array.isArray(source) ? source : [source];
    const index = await indexSources(sources, "image", opts.signal);
    const ops = await this.opsOrUndefined();
    const results: DiscoveredImageModel[] = [];

    for (const pipeline of this.pipelines) {
      throwIfAborted(opts.signal);
      if (!acceptsFolders(pipeline, index)) continue;
      const match = pipeline.detect(index);
      if (!match) continue;

      const resolved = pipeline.components.map((c) => [c, resolveCoverage(c, index)] as const);
      const components = resolved.map(([, r]) => r.status);
      const variantOk = match.variant?.supported ?? true;
      results.push({
        pipeline: { id: pipeline.id, name: pipeline.name },
        variant: match.variant,
        components,
        complete: variantOk && components.every((c) => c.status === "located"),
        compatibility: compatibility(pipeline, resolved, ops),
        suggestedName: suggestName(sources),
      });
    }
    return results;
  }

  download(_request: DownloadRequest, opts: CallOptions = {}): AsyncIterable<DownloadEvent | ErrorEvent> {
    return eventStream<DownloadEvent>(async () => {
      throw new HostError("download-failed", "Downloads are not implemented yet");
    }, opts.signal);
  }

  async addModel(config: ImageModelConfiguration): Promise<ImageModelEntry> {
    const pipeline = this.pipeline(config.pipelineId);
    const { statuses } = await this.verify(pipeline, config);
    const bad = statuses.find((s) => s.status !== "located");
    if (bad) {
      const code = bad.status === "missing" ? "incomplete" : bad.status;
      throw new HostError(code, `${bad.label} is ${bad.status}`, { component: bad.id, status: bad });
    }
    const stored: StoredModel = { id: crypto.randomUUID(), name: config.name, pipelineId: pipeline.id, configuration: config };
    await this.store.put(stored);
    return this.toEntry(stored);
  }

  async listModels(): Promise<ImageModelEntry[]> {
    return Promise.all((await this.store.list()).map((m) => this.toEntry(m)));
  }

  async removeModel(id: string): Promise<void> {
    if (this.loaded.has(id)) await this.unloadModel(id);
    await this.store.delete(id);
  }

  loadModel(id: string, options: LoadOptions = {}, opts: CallOptions = {}): AsyncIterable<LoadEvent | ErrorEvent> {
    return eventStream<LoadEvent>(async ({ emit, signal }) => {
      const stored = await this.storedModel(id);
      const pipeline = this.pipeline(stored.pipelineId);
      const context = await this.getContext();
      const ops = this.ops(context);

      const missing = missingOps(pipelineOps(pipeline), ops);
      if (missing.length) {
        throw new HostError("unsupported", `This device does not support: ${missing.join(", ")}`, { missingOps: missing });
      }

      const { resolved, statuses } = await this.verify(pipeline, stored.configuration, signal);
      const bad = statuses.find((s) => s.status !== "located");
      if (bad) throw new HostError("missing-files", `${bad.label} is ${bad.status}`, { component: bad.id, status: bad });

      const precision = new Map<string, MLOperandDataType>();
      for (const component of pipeline.components) {
        const tensors = [...resolved.get(component.id)!.tensors!.values()];
        precision.set(component.id, resolvePrecision(component, tensors, ops, options.precision).computeType);
      }
      emit({ type: "progress", stage: "check", done: 1, total: 1, precision: Object.fromEntries(precision) });

      const shape = defaultShape(pipeline);
      const built = new Map<string, BuiltComponent>();
      try {
        for (const component of pipeline.components) {
          const r = resolved.get(component.id)!;
          const env = { shape, computeType: precision.get(component.id)! };
          built.set(
            component.id,
            await buildComponent(context, component, r.tensors!, r.scheme, env, {
              signal,
              onProgress: (p) => emit({ type: "progress", stage: p.stage, component: component.id, done: p.done, total: p.total }),
            }),
          );
        }
      } catch (err) {
        for (const b of built.values()) b.graph.destroy();
        throw err;
      }

      await this.unloadModel(id);
      this.loaded.set(id, { stored, pipeline, context, precision, resolved, built, shape, queue: Promise.resolve() });
      return {
        type: "loaded",
        model: { id, precision: Object.fromEntries(precision), shape },
      };
    }, opts.signal);
  }

  async unloadModel(id: string): Promise<void> {
    const model = this.loaded.get(id);
    if (!model) return;
    model.running?.abort(new HostError("aborted", "Model unloaded"));
    await model.queue.catch(() => {});
    for (const b of model.built.values()) b.graph.destroy();
    this.loaded.delete(id);
  }

  generate(request: ImageGenerationRequest, opts: CallOptions = {}): AsyncIterable<ImageGenerationEvent | ErrorEvent> {
    return eventStream<ImageGenerationEvent>(async ({ emit, signal }) => {
      const model = this.loaded.get(request.modelId);
      if (!model) throw new HostError("not-loaded", "Load the model before generating", { modelId: request.modelId });
      const action = model.pipeline.actions[request.action];
      if (!action) throw new HostError("invalid-input", `Unknown action "${request.action}"`);

      emit({ type: "progress", stage: "validate" });
      const parsed = action.input.safeParse(request.input);
      if (!parsed.success) {
        throw new HostError("invalid-input", "Input does not match the action schema", { issues: parsed.error.issues });
      }

      const run = async () => {
        const controller = new AbortController();
        const onAbort = () => controller.abort(signal.reason);
        signal.addEventListener("abort", onAbort, { once: true });
        model.running = controller;
        try {
          const ctx = this.actionContext(model, controller.signal, emit);
          const output = await action.run(ctx, parsed.data);
          return { type: "output" as const, output: action.output.parse(output) as Record<string, unknown> };
        } finally {
          signal.removeEventListener("abort", onAbort);
          model.running = undefined;
        }
      };
      const result = model.queue.then(run, run);
      model.queue = result.catch(() => {});
      return result;
    }, opts.signal);
  }

  // internals

  private actionContext(
    model: LoadedModel,
    signal: AbortSignal,
    emit: (e: ImageGenerationEvent) => void,
  ): ActionContext {
    const { context, pipeline } = model;
    const component = (id: string) => {
      const c = pipeline.components.find((x) => x.id === id);
      if (!c) throw new Error(`Unknown component "${id}"`);
      return c;
    };
    const env = (c: Component): BuildEnv => ({ shape: model.shape, computeType: model.precision.get(c.id)! });

    return {
      signal,
      ensureShape: async (shape) => {
        if (sameShape(shape, model.shape)) return;
        const dependent = pipeline.components.filter((c) => c.shapeDependent);
        for (let i = 0; i < dependent.length; i++) {
          throwIfAborted(signal);
          const c = dependent[i];
          emit({ type: "progress", stage: "rebuild", step: i + 1, total: dependent.length });
          const r = model.resolved.get(c.id)!;
          const next = await buildComponent(context, c, r.tensors!, r.scheme, { shape, computeType: model.precision.get(c.id)! }, { signal });
          model.built.get(c.id)?.graph.destroy();
          model.built.set(c.id, next);
        }
        model.shape = shape;
      },
      dispatch: async (id, inputs) => {
        throwIfAborted(signal);
        const c = component(id);
        const built = model.built.get(id)!;
        const outputs: Record<string, MLTensor> = {};
        for (const [name, spec] of Object.entries(c.outputs(built.env))) {
          outputs[name] = await context.createTensor({ dataType: spec.dataType, shape: spec.shape, readable: true });
        }
        context.dispatch(built.graph, inputs, outputs);
        return outputs;
      },
      tensor: async (spec: TensorSpec, data?: ArrayBufferView) => {
        const t = await context.createTensor({ dataType: spec.dataType, shape: spec.shape, writable: true });
        if (data) context.writeTensor(t, data);
        return t;
      },
      read: (t) => context.readTensor(t),
      computeType: (id) => env(component(id)).computeType,
      asset: <T>(name: string) => {
        const key = `${pipeline.id}/${name}`;
        if (!this.assets.has(key)) throw new Error(`Asset "${name}" was not loaded`);
        return this.assets.get(key) as T;
      },
      scheduler: (id, steps) => getScheduler(id).create(sdNoiseSchedule, steps),
      rng: (seed) => new Rng(seed),
      encodePng,
      progress: (e) => emit({ type: "progress", ...e }),
      warn: (code, message, details) => emit({ type: "warning", code, message, details }),
    };
  }

  private async verify(pipeline: ImagePipeline, config: ImageModelConfiguration, signal?: AbortSignal) {
    const index = await indexSources(uniqueSources(Object.values(config.components).map((l) => l.source)), "image", signal);
    const resolved = new Map(pipeline.components.map((c) => [c.id, resolveCoverage(c, index)]));
    return { index, resolved, statuses: [...resolved.values()].map((r) => r.status) };
  }

  private async toEntry(stored: StoredModel): Promise<ImageModelEntry> {
    const pipeline = this.pipeline(stored.pipelineId);
    return {
      id: stored.id,
      name: stored.name,
      pipeline: { id: pipeline.id, name: pipeline.name },
      configuration: stored.configuration,
      availability: "available",
      actions: describeActions(pipeline),
      loaded: this.loaded.has(stored.id),
    };
  }

  private async storedModel(id: string): Promise<StoredModel> {
    const stored = await this.store.get(id);
    if (!stored) throw new HostError("unknown-model", `No model with id ${id}`);
    return stored;
  }

  private pipeline(id: string): ImagePipeline {
    const pipeline = this.pipelines.find((p) => p.id === id);
    if (!pipeline) throw new HostError("unknown-model", `Unknown pipeline "${id}"`);
    return pipeline;
  }

  private getContext(): Promise<MLContext> {
    this.context ??= createContext();
    return this.context;
  }

  private ops(context: MLContext): OpDataTypes {
    const ops = opDataTypes(context);
    if (this.options.stubMissingOp) delete ops[this.options.stubMissingOp];
    return ops;
  }

  private async opsOrUndefined(): Promise<OpDataTypes | undefined> {
    if (!webnnAvailable()) return undefined;
    return this.ops(await this.getContext());
  }
}

function describeActions(pipeline: ImagePipeline): ActionDescriptor[] {
  return Object.entries(pipeline.actions).map(([name, action]) => ({
    name,
    task: action.task,
    label: action.label,
    input: toActionSchema(action.input),
    output: toActionSchema(action.output),
  }));
}

function acceptsFolders(pipeline: ImagePipeline, index: SourceIndex): boolean {
  return index.folders.every(
    (f) => !f.className || !pipeline.diffusersClassNames || pipeline.diffusersClassNames.includes(f.className),
  );
}

function compatibility(
  pipeline: ImagePipeline,
  resolved: (readonly [Component, ResolvedComponent])[],
  ops: OpDataTypes | undefined,
): DiscoveredImageModel["compatibility"] {
  if (!ops) return { ok: false, missingOps: [], precisions: [] };
  const missing = missingOps(pipelineOps(pipeline), ops);
  let precisions: MLOperandDataType[] = ["float16", "float32"];
  for (const [component, r] of resolved) {
    const sources = r.tensors ? [...new Set([...r.tensors.values()].map((e: TensorEntry) => e.dataType))] : [];
    const reachable = supportedFloatTypes(component, ops).filter((t) =>
      sources.every((s) => !s.startsWith("float") && s !== "bfloat16" ? true : canConvert(s, t)),
    );
    precisions = precisions.filter((t) => reachable.includes(t));
  }
  return { ok: missing.length === 0 && precisions.length > 0, missingOps: missing, precisions };
}

function uniqueSources(sources: ImageModelSource[]): ImageModelSource[] {
  const seen = new Set<unknown>();
  return sources.filter((s) => {
    const key = s.kind === "handle" ? s.handle : s.kind === "path" ? s.path : s.url;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function suggestName(sources: ImageModelSource[]): string {
  const first = sources[0];
  const name = first.kind === "handle" ? first.handle.name : first.kind === "path" ? first.path : first.url;
  return name.replace(/^.*[\\/]/, "").replace(/\.[^.]+$/, "");
}

function sameShape(a: BuildEnv["shape"], b: BuildEnv["shape"]): boolean {
  return a.width === b.width && a.height === b.height && a.frames === b.frames;
}

export type { ComponentStatus };
