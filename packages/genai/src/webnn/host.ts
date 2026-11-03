import {
  HostError,
  toActionSchema,
  type ActionDescriptor,
  type CallOptions,
  type ComponentLocation,
  type ComponentStatus,
  type DefaultSource,
  type ErrorEvent,
  type FileLocation,
  type HostDescription,
  type ImageGenerationEvent,
  type ImageGenerationHost,
  type ImageGenerationRequest,
  type ImageModelConfiguration,
  type ImageModelEntry,
  type ImageModelSource,
  type ImportEvent,
  type ImportResult,
  type InitializeEvent,
  type InputAnswer,
  type InputRequiredEvent,
  type LoadEvent,
  type LoadOptions,
  type LocateComponentRequest,
} from "../protocol";
import { isFileComponent, type AnyComponent, type BuildEnv, type Component, type TensorSpec } from "./core/component";
import { encodePng } from "./core/runtime/png";
import { Rng } from "./core/runtime/rng";
import { throwIfAborted } from "./core/runtime/scheduling";
import { eventStream } from "./core/runtime/stream";
import { createContext, missingOps, opDataTypes, webnnAvailable, type OpDataTypes } from "./core/webnn/context";
import { canConvert } from "./core/weights/convert";
import { resolveCoverage, type Downloads, type ResolvedComponent } from "./core/weights/coverage";
import { buildComponent, type BuiltComponent } from "./core/weights/loader";
import { resolvePrecision, supportedFloatTypes } from "./core/weights/precision";
import { indexComponentRoot, indexSource, type SourceIndex, type TensorEntry } from "./core/weights/readers";
import { appDownloads, DOWNLOADS, downloadFiles, downloadPath, lookupSizes } from "./download";
import { allComponents, defaultShape, pipelineOps, type ActionContext, type DetectResult, type ImagePipeline } from "./image/pipeline";
import { imagePipelines } from "./image/registry";
import { getScheduler, schedulerCatalog, sdNoiseSchedule } from "./image/schedulers";
import { InputBroker, type Ask } from "./input";
import { ModelsDir, type StoredConfiguration } from "./models-dir";
import { ensureDirectory, Roots, type HandleStore } from "./roots";

export interface BrowserImageHostOptions {
  pipelines?: ImagePipeline[];
  /** Where the app directory and import handles persist; default IndexedDB. */
  handles?: HandleStore;
  /** Used only to download default sources during `importModel`. */
  fetch?: typeof fetch;
  /** Dev-only: pretend the device lacks this op (quickstart scenario 1b). */
  stubMissingOp?: string;
}

interface App {
  dir: FileSystemDirectoryHandle;
  models: ModelsDir;
  downloads: Downloads;
}

interface LoadedModel {
  id: string;
  pipeline: ImagePipeline;
  context: MLContext;
  precision: Map<string, MLOperandDataType>;
  resolved: Map<string, ResolvedComponent>;
  built: Map<string, BuiltComponent>;
  /** Parsed file components. */
  files: Map<string, unknown>;
  shape: BuildEnv["shape"];
  /** Serializes generations on this model. */
  queue: Promise<unknown>;
  running?: AbortController;
}

type Handle = FileSystemFileHandle | FileSystemDirectoryHandle;

const VERSION = "0.0.0";

export class BrowserImageHost implements ImageGenerationHost {
  private readonly pipelines: ImagePipeline[];
  private readonly roots: Roots;
  private readonly input = new InputBroker();
  private readonly loaded = new Map<string, LoadedModel>();
  /** Imports registered in this session; kept until the next `initialize` even if unreferenced. */
  private readonly sessionImports = new Set<string>();
  private app?: App;
  private context?: Promise<MLContext>;

  constructor(private readonly options: BrowserImageHostOptions = {}) {
    this.pipelines = options.pipelines ?? imagePipelines;
    this.roots = new Roots(options.handles);
  }

  static async create(options: BrowserImageHostOptions = {}): Promise<BrowserImageHost> {
    return new BrowserImageHost(options);
  }

  async describe(): Promise<HostDescription> {
    const ops = await this.opsOrUndefined();
    const dataTypes = ops ? [...new Set(Object.values(ops).flat())].filter((t) => t.startsWith("float")) : undefined;
    return {
      host: { id: "webnn-browser", name: "WebNN (browser)", version: VERSION },
      initialized: this.app !== undefined,
      sourceKinds: ["handle"],
      device: webnnAvailable()
        ? { available: true, dataTypes }
        : { available: false, reason: "This browser does not support WebNN (navigator.ml is unavailable)." },
      catalogs: {
        scheduler: schedulerCatalog.map(({ id, label, description }) => ({ id, label, description })),
      },
      pipelines: this.pipelines.map(({ id, name }) => ({ id, name })),
    };
  }

  initialize(opts: CallOptions = {}): AsyncIterable<InitializeEvent> {
    return eventStream<InitializeEvent>(async ({ emit, signal }) => {
      const ask = this.asker(emit, signal);
      let dir = await this.roots.appDirectory();
      if (!dir) {
        const answer = await ask({
          kind: "select-directory",
          message: "Choose a folder for app data: model configurations and downloaded model files.",
          purpose: "app",
        });
        if (answer.kind === "declined") throw new HostError("declined", "An app directory is required");
        const handle = handleOf(answer.kind === "select-directory" ? answer.source : undefined);
        if (handle.kind !== "directory") throw new HostError("invalid-input", "The app directory must be a folder");
        dir = handle;
      }

      if ((await dir.queryPermission({ mode: "readwrite" })) !== "granted") {
        const appDir = dir;
        const answer = await ask(
          { kind: "permission", message: `Allow read and write access to ${dir.name}.`, target: { type: "app" } },
          async () => void (await appDir.requestPermission({ mode: "readwrite" })),
        );
        if (answer.kind === "declined") throw new HostError("declined", "Access to the app directory was declined");
        if ((await dir.queryPermission({ mode: "readwrite" })) !== "granted") {
          throw new HostError("permission-required", `Read and write access to ${dir.name} was not granted`);
        }
      }

      await this.roots.setAppDirectory(dir);
      const models = await ensureDirectory(dir, "models");
      await ensureDirectory(dir, DOWNLOADS);
      this.app = { dir, models: new ModelsDir(models), downloads: appDownloads(dir) };
      this.sessionImports.clear();
      await this.forgetUnreferenced();
      return { type: "ready", appDirectory: { name: dir.name } };
    }, opts.signal);
  }

  respond(requestId: string, answer: InputAnswer): Promise<void> {
    // No await before this call: permission answers must reach requestPermission within the gesture.
    return this.input.respond(requestId, answer);
  }

  importModel(source: ImageModelSource, opts: CallOptions = {}): AsyncIterable<ImportEvent> {
    return eventStream<ImportEvent>(async ({ emit, signal }) => {
      const app = this.requireApp();
      const ask = this.asker(emit, signal);
      const handle = handleOf(source);
      const location = await this.register(handle);
      const root = (await this.roots.rootFor(location))!;

      emit({ type: "progress", stage: "read" });
      const index = await indexSource(root, "image", signal);

      const [pipeline, match] = await this.detect(index, handle.name, ask);
      const components = allComponents(pipeline);
      const resolved = new Map<string, ResolvedComponent>();
      for (const c of components) resolved.set(c.id, await resolveCoverage(c, index, { downloads: app.downloads }));

      if (match.variant?.supported ?? true) {
        await this.downloadMissing(components, resolved, index, { emit, signal, ask });
        await this.pickMissing(components, resolved, handle.name, { emit, signal, ask });
      }

      const statuses = components.map((c) => resolved.get(c.id)!.status);
      const complete = (match.variant?.supported ?? true) && statuses.every((s) => s.status === "located");
      const suggestedName = handle.name.replace(/\.[^.]+$/, "");
      const result: ImportResult = {
        source: location,
        pipeline: { id: pipeline.id, name: pipeline.name },
        variant: match.variant,
        components: statuses,
        complete,
        compatibility: compatibility(pipeline, resolved, await this.opsOrUndefined()),
        suggestedName,
      };
      if (complete) {
        result.configuration = {
          name: suggestedName,
          pipeline: pipeline.id,
          ...(match.variant ? { variant: match.variant.id } : {}),
          components: Object.fromEntries(
            statuses.map((s) => [s.id, (s as Extract<ComponentStatus, { status: "located" }>).location]),
          ),
        };
      }
      return { type: "done", result };
    }, opts.signal);
  }

  async locateComponent(request: LocateComponentRequest): Promise<ComponentStatus> {
    this.requireApp();
    const pipeline = this.pipeline(request.pipelineId);
    const component = allComponents(pipeline).find((c) => c.id === request.componentId);
    if (!component) {
      throw new HostError("unknown-model", `${pipeline.name} has no component "${request.componentId}"`, {
        componentId: request.componentId,
      });
    }
    return (await this.locate(component, handleOf(request.source))).status;
  }

  async addModel(config: ImageModelConfiguration): Promise<ImageModelEntry> {
    const app = this.requireApp();
    const pipeline = this.pipeline(config.pipeline);
    for (const component of allComponents(pipeline)) {
      const location = config.components[component.id];
      if (!location) {
        throw new HostError("incomplete", `${component.label} has no location`, { component: component.id });
      }
      const { status } = await this.verify(component, location);
      if (status.status !== "located") {
        const code = status.status === "missing" ? "incomplete" : status.status;
        throw new HostError(code, `${component.label} is ${status.status}`, { component: component.id, status });
      }
    }
    const id = await app.models.add(config);
    return this.toEntry({ id, configuration: config });
  }

  async listModels(): Promise<ImageModelEntry[]> {
    const app = this.requireApp();
    return Promise.all((await app.models.list()).map((m) => this.toEntry(m)));
  }

  async removeModel(id: string): Promise<void> {
    const app = this.requireApp();
    if (this.loaded.has(id)) await this.unloadModel(id);
    await app.models.delete(id);
    await this.forgetUnreferenced();
  }

  loadModel(id: string, options: LoadOptions = {}, opts: CallOptions = {}): AsyncIterable<LoadEvent> {
    return eventStream<LoadEvent>(async ({ emit, signal }) => {
      const app = this.requireApp();
      const stored = await app.models.get(id);
      if (!stored) throw new HostError("unknown-model", `No model with id ${id}`);
      if ("invalid" in stored) throw new HostError("unknown-model", `Model ${id} is invalid: ${stored.invalid}`);
      const { configuration } = stored;
      const pipeline = this.pipeline(configuration.pipeline);
      await this.ensureImportAccess(configuration, this.asker(emit, signal));

      const context = await this.getContext();
      const ops = this.ops(context);
      const missing = missingOps(pipelineOps(pipeline), ops);
      if (missing.length) {
        throw new HostError("unsupported", `This device does not support: ${missing.join(", ")}`, { missingOps: missing });
      }

      const resolved = new Map<string, ResolvedComponent>();
      const missingFiles: FileLocation[] = [];
      for (const component of allComponents(pipeline)) {
        const location = configuration.components[component.id];
        if (!location) throw new HostError("incomplete", `${component.label} has no location`, { component: component.id });
        const r = await this.verify(component, location, signal);
        if (r.status.status === "missing") missingFiles.push(location.location);
        else if (r.status.status !== "located") {
          throw new HostError(r.status.status, `${component.label} is ${r.status.status}`, {
            component: component.id,
            status: r.status,
          });
        }
        resolved.set(component.id, r);
      }
      if (missingFiles.length) {
        throw new HostError("missing-files", "Some model files are missing", { missingFiles });
      }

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

      const files = new Map((pipeline.files ?? []).map((f) => [f.id, resolved.get(f.id)!.value]));
      await this.unloadModel(id);
      this.loaded.set(id, { id, pipeline, context, precision, resolved, built, files, shape, queue: Promise.resolve() });
      return { type: "loaded", model: { id, precision: Object.fromEntries(precision), shape } };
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
      this.requireApp();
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

  // internals: importing

  private async detect(index: SourceIndex, name: string, ask: Ask): Promise<[ImagePipeline, DetectResult]> {
    const matches: [ImagePipeline, DetectResult][] = [];
    for (const pipeline of this.pipelines) {
      if (!acceptsFolders(pipeline, index)) continue;
      const match = pipeline.detect(index);
      if (match) matches.push([pipeline, match]);
    }
    if (!matches.length) throw new HostError("no-match", `No pipeline recognises ${name}`, { source: name });
    if (matches.length === 1) return matches[0];

    const answer = await ask({
      kind: "choose",
      message: `Several pipelines can use ${name}. Which one is it?`,
      options: matches.map(([p, m]) => ({
        id: p.id,
        label: p.name,
        description: [m.confidence === "exact" ? "Exact match" : "Likely match", m.variant && `variant ${m.variant.id}`]
          .filter(Boolean)
          .join(", "),
      })),
    });
    if (answer.kind === "declined") throw new HostError("declined", "No pipeline was chosen");
    const chosen = matches.find(([p]) => answer.kind === "choose" && p.id === answer.id);
    if (!chosen) throw new HostError("invalid-input", "The chosen pipeline is not one of the options");
    return chosen;
  }

  /** Step 4: per default source still needed, confirm and download, then re-check (network only here). */
  private async downloadMissing(
    components: AnyComponent[],
    resolved: Map<string, ResolvedComponent>,
    index: SourceIndex,
    io: { emit: (e: ImportEvent) => void; signal: AbortSignal; ask: Ask },
  ): Promise<void> {
    const app = this.requireApp();
    const groups = new Map<string, { source: DefaultSource; files: Set<string>; components: AnyComponent[] }>();
    for (const c of components) {
      const first = c.sources?.[0];
      if (resolved.get(c.id)!.status.status !== "missing" || !first) continue;
      const key = `${first.source.repo}@${first.source.revision ?? ""}`;
      const group = groups.get(key) ?? { source: first.source, files: new Set<string>(), components: [] };
      for (const f of first.files) group.files.add(f);
      group.components.push(c);
      groups.set(key, group);
    }

    for (const { source, files, components: needing } of groups.values()) {
      const listed = await lookupSizes(source, [...files], this.fetch, io.signal);
      const known = listed.every((f) => f.bytes !== undefined);
      const answer = await io.ask({
        kind: "confirm-download",
        message: `Download ${needing.map((c) => c.label).join(", ")} from ${source.repo}?`,
        source,
        files: listed,
        ...(known ? { totalBytes: listed.reduce((n, f) => n + f.bytes!, 0) } : {}),
        destination: { type: "app", path: downloadPath(source) },
      });
      if (answer.kind === "declined") continue;
      await downloadFiles(app.dir, source, listed, {
        fetch: this.fetch,
        signal: io.signal,
        onProgress: (p) => io.emit({ type: "progress", stage: "download", ...p }),
      });
      for (const c of needing) resolved.set(c.id, await resolveCoverage(c, index, { downloads: app.downloads }));
    }
  }

  /** Step 5: ask for files for components still missing; declined → stays missing. */
  private async pickMissing(
    components: AnyComponent[],
    resolved: Map<string, ResolvedComponent>,
    name: string,
    io: { emit: (e: ImportEvent) => void; signal: AbortSignal; ask: Ask },
  ): Promise<void> {
    for (const c of components) {
      if (resolved.get(c.id)!.status.status !== "missing") continue;
      const file = isFileComponent(c);
      const answer = await io.ask({
        kind: "select-files",
        message: `${name} has no ${c.label}. Pick ${file ? "the folder that holds it" : "a file that contains it"}.`,
        component: { id: c.id, label: c.label },
        directory: file,
        ...(file ? {} : { extensions: [".safetensors"] }),
      });
      if (answer.kind !== "select-files") continue;
      io.emit({ type: "progress", stage: "verify", path: c.id });
      const located = await this.locate(c, handleOf(answer.source), io.signal);
      if (located.status.status !== "missing") resolved.set(c.id, located);
    }
  }

  /** Check one picked file or folder against one component (no downloads). */
  private async locate(component: AnyComponent, handle: Handle, signal?: AbortSignal): Promise<ResolvedComponent> {
    const location = await this.register(handle);
    const root = (await this.roots.rootFor(location))!;
    const folders = isFileComponent(component) || handle.kind === "file"
      ? [undefined]
      : [undefined, ...new Set(component.mapping.map((s) => s.folder).filter(Boolean))];
    let result: ResolvedComponent | undefined;
    for (const group of folders) {
      const index = await indexComponentRoot(root, "image", { group, signal });
      result = await resolveCoverage(component, index, isFileComponent(component) ? { folder: "" } : {});
      if (result.status.status !== "missing") return result;
    }
    return result!;
  }

  /** Re-check a configured location for one component (addModel, loadModel). */
  private async verify(component: AnyComponent, configured: ComponentLocation, signal?: AbortSignal): Promise<ResolvedComponent> {
    const { id, label } = component;
    const root = await this.roots.rootFor(configured.location);
    if (!root) return { status: { id, label, status: "missing", sources: [] } };
    if (isFileComponent(component)) {
      const index = await indexComponentRoot(root, "image", { signal });
      return resolveCoverage(component, index, { scheme: configured.scheme, folder: "" });
    }
    const scheme = component.mapping.find((s) => s.id === configured.scheme);
    if (!scheme) {
      return {
        status: { id, label, status: "mismatch", location: configured, missing: [], mismatched: [], reason: `Unknown naming scheme "${configured.scheme}"` },
      };
    }
    const index = await indexComponentRoot(root, "image", { group: scheme.folder, signal });
    return resolveCoverage(component, index, { scheme: scheme.id });
  }

  // internals: model list

  private async toEntry(stored: StoredConfiguration): Promise<ImageModelEntry> {
    const configuration = stored.configuration as ImageModelConfiguration;
    const pipeline = this.pipelines.find((p) => p.id === stored.configuration?.pipeline);
    const base = {
      id: stored.id,
      name: stored.configuration?.name ?? stored.id,
      pipeline: { id: pipeline?.id ?? String(stored.configuration?.pipeline ?? ""), name: pipeline?.name ?? "Unknown pipeline" },
      configuration,
      loaded: this.loaded.has(stored.id),
    };
    if ("invalid" in stored) return { ...base, availability: "invalid", reason: stored.invalid, actions: [] };
    if (!pipeline) {
      return { ...base, availability: "invalid", reason: `Unknown pipeline "${configuration.pipeline}"`, actions: [] };
    }

    const actions = describeActions(pipeline);
    const missingFiles: FileLocation[] = [];
    let needsPermission = false;
    for (const { location } of Object.values(configuration.components)) {
      const permission = await this.roots.permission(location);
      if (permission === "unknown") {
        missingFiles.push(location);
        continue;
      }
      if (permission !== "granted") {
        needsPermission = true;
        continue;
      }
      if (!(await exists(await this.roots.rootFor(location)))) missingFiles.push(location);
    }
    if (missingFiles.length) return { ...base, availability: "missing-files", missingFiles, actions };
    return { ...base, availability: needsPermission ? "needs-permission" : "available", actions };
  }

  /** Ask for read access to each import the configuration references (FR: permission requests). */
  private async ensureImportAccess(configuration: ImageModelConfiguration, ask: Ask): Promise<void> {
    const ids = new Set(
      Object.values(configuration.components).flatMap(({ location }) => (location.type === "import" ? [location.id] : [])),
    );
    for (const id of ids) {
      const handle = await this.roots.importHandle(id);
      if (!handle || (await handle.queryPermission({ mode: "read" })) === "granted") continue;
      const answer = await ask(
        { kind: "permission", message: `Allow access to ${handle.name}.`, target: { type: "import", id, name: handle.name } },
        async () => void (await handle.requestPermission({ mode: "read" })),
      );
      if (answer.kind === "declined" || (await handle.queryPermission({ mode: "read" })) !== "granted") {
        throw new HostError("permission-required", `Access to ${handle.name} was not granted`, { importId: id });
      }
    }
  }

  private async forgetUnreferenced(): Promise<void> {
    const referenced = new Set(this.sessionImports);
    for (const stored of await this.requireApp().models.list()) {
      for (const value of Object.values(stored.configuration?.components ?? {})) {
        const location = (value as Partial<ComponentLocation> | undefined)?.location;
        if (location?.type === "import") referenced.add(location.id);
      }
    }
    await this.roots.forgetUnreferenced(referenced);
  }

  private async register(handle: Handle): Promise<FileLocation> {
    const location = await this.roots.register(handle);
    if (location.type === "import") this.sessionImports.add(location.id);
    return location;
  }

  // internals: generation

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
      file: <T>(id: string) => {
        if (!model.files.has(id)) throw new Error(`Unknown file component "${id}"`);
        return model.files.get(id) as T;
      },
      scheduler: (id, steps) => getScheduler(id).create(sdNoiseSchedule, steps),
      rng: (seed) => new Rng(seed),
      encodePng,
      progress: (e) => emit({ type: "progress", ...e }),
      warn: (code, message, details) => emit({ type: "warning", code, message, details }),
    };
  }

  // internals: misc

  private asker(emit: (e: InputRequiredEvent) => void, signal: AbortSignal): Ask {
    return (body, onAnswer) => this.input.ask(body, emit, signal, onAnswer);
  }

  private requireApp(): App {
    if (!this.app) throw new HostError("not-initialized", "Call initialize() and wait for ready first");
    return this.app;
  }

  private get fetch(): typeof fetch {
    return this.options.fetch ?? globalThis.fetch.bind(globalThis);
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

function handleOf(source: ImageModelSource | undefined): Handle {
  if (source?.kind !== "handle") {
    throw new HostError("no-reader", `The browser host only accepts file handles (got "${source?.kind}")`);
  }
  return source.handle;
}

async function exists(root: { handle: Handle } | null): Promise<boolean> {
  if (!root) return false;
  if (root.handle.kind === "directory") return true;
  try {
    await root.handle.getFile();
    return true;
  } catch {
    return false;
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
  resolved: Map<string, ResolvedComponent>,
  ops: OpDataTypes | undefined,
): ImportResult["compatibility"] {
  if (!ops) return { ok: false, missingOps: [], precisions: [] };
  const missing = missingOps(pipelineOps(pipeline), ops);
  let precisions: MLOperandDataType[] = ["float16", "float32"];
  for (const component of pipeline.components) {
    const tensors = resolved.get(component.id)?.tensors;
    const sources = tensors ? [...new Set([...tensors.values()].map((e: TensorEntry) => e.dataType))] : [];
    const reachable = supportedFloatTypes(component, ops).filter((t) =>
      sources.every((s) => (!s.startsWith("float") && s !== "bfloat16" ? true : canConvert(s, t))),
    );
    precisions = precisions.filter((t) => reachable.includes(t));
  }
  return { ok: missing.length === 0 && precisions.length > 0, missingOps: missing, precisions };
}

function sameShape(a: BuildEnv["shape"], b: BuildEnv["shape"]): boolean {
  return a.width === b.width && a.height === b.height && a.frames === b.frames;
}

export type { ComponentStatus };
