# Contract: Browser Host Pipeline API

Internals of the browser host (`@ahoge/genai/webnn`) used by pipeline authors. Clients never see
these; they see [host-protocol.md](./host-protocol.md). Signatures are normative; refine names
during implementation only by updating this file.

## Components

```ts
type TensorSpec = { dataType: MLOperandDataType; shape: readonly number[] };

interface BuildEnv {
  shape: { width: number; height: number; frames?: number };
  computeType: MLOperandDataType;                // resolved precision for this component
}

interface Component<I extends string = string, O extends string = string> {
  id: string;
  label: string;
  inputs(env: BuildEnv): Record<I, TensorSpec>;
  outputs(env: BuildEnv): Record<O, TensorSpec>;
  weights: Record<string, TensorSpec>;           // manifest, canonical names, checkpoint-agnostic dtype
  mapping: NameScheme[];                         // see weights-api.md
  downloads?: DownloadOption[];                  // protocol type; known sources when missing
  ops: string[];                                 // WebNN ops used
  shapeDependent: boolean;
  precision?: { prefer?: MLOperandDataType[]; require?: MLOperandDataType[]; reason?: string };
  build(builder: MLGraphBuilder, inputs: Record<I, MLOperand>,
        w: (name: string) => MLOperand, env: BuildEnv): Record<O, MLOperand>;
}

function defineComponent<I extends string, O extends string>(c: Component<I, O>): Component<I, O>;
```

## Pipelines

```ts
interface Range { multipleOf: number; min: number; max: number; default: number }
interface ShapeConstraint { width: Range; height: Range; frames?: Range }

interface ImagePipelineDefinition {
  id: string;
  name: string;
  components: Component[];
  assets?: Record<string, () => Promise<unknown>>;   // bundled resources, fetched at host startup
  shape: ShapeConstraint;
  requirements: { ops: string[] };
  predictionType?: "epsilon" | "v_prediction" | "flow";
  schedulers?: { compatible: string[]; default: string };
  diffusersClassNames?: string[];                     // accepted model_index.json _class_name
  detect(index: SourceIndex): DetectResult | null;    // null = not this pipeline
  actions: Record<string, Action>;
}

interface DetectResult {
  variant?: { id: string; supported: boolean; reason?: string };
  confidence: "exact" | "likely";                     // informational; all matches are returned
}

function defineImagePipeline(def: ImagePipelineDefinition): ImagePipeline;
```

`SourceIndex` (weights-api.md) is the combined, headers-only view of the source(s). After
`detect`, core computes per-component coverage from `mapping`, attaches `downloads` for missing
components, and computes device compatibility — pipelines do not do this themselves.

Definition-time checks: scheduler ids exist in the catalog and support `predictionType`; action
schemas implementing a task obey the task rules; component ids unique.

## Actions

```ts
interface Action<In extends z.ZodObject = z.ZodObject, Out extends z.ZodObject = z.ZodObject> {
  label: string;
  task?: string;
  input: In;                          // exported as JSON Schema in ActionDescriptor
  output: Out;
  run(ctx: ActionContext, input: z.output<In>): Promise<z.input<Out>>;
}

interface ActionContext {
  ensureShape(shape: BuildEnv["shape"]): Promise<void>;   // rebuilds shape-dependent components
  dispatch(componentId: string, inputs: Record<string, MLTensor>): Promise<Record<string, MLTensor>>;
  tensor(spec: TensorSpec, data?: ArrayBufferView): Promise<MLTensor>;   // WebNN createTensor is async
  read(t: MLTensor): Promise<ArrayBuffer>;
  computeType(componentId: string): MLOperandDataType;
  asset<T>(name: string): T;           // assets are preloaded by BrowserImageHost.create()
  scheduler(id: string, steps: number): SchedulerInstance;
  rng(seed: number): Rng;
  encodePng(rgba: Uint8ClampedArray, width: number, height: number): Promise<Uint8Array>;
  progress(e: { stage: "rebuild" | "encode" | "denoise" | "decode"; step?: number; total?: number }): void;
  warn(code: string, message: string, details?: Record<string, unknown>): void;
  signal: AbortSignal;
}

function defineAction<In extends z.ZodObject, Out extends z.ZodObject>(a: Action<In, Out>): Action<In, Out>;
```

## Schedulers

```ts
interface Scheduler {
  id: string; label: string; description: string;
  supports: { predictionType: ("epsilon" | "v_prediction" | "flow")[] };
  create(config: NoiseScheduleConfig, steps: number): SchedulerInstance;
}
interface SchedulerInstance {
  timesteps: Float32Array;
  initNoiseSigma: number;
  scaleInput(sample: Float32Array, i: number): Float32Array;
  step(modelOutput: Float32Array, i: number, sample: Float32Array, rng: Rng): Float32Array;
}
function schedulerField(p: { compatible: string[]; default: string }): z.ZodEnum;  // catalog hint
const schedulers: Scheduler[];        // feeds HostDescription.catalogs.scheduler
```

## Shape fields

```ts
function sizeFields(c: ShapeConstraint): { width: z.ZodNumber; height: z.ZodNumber };
```

## Registry

`registry.ts` lists pipelines. Adding a pipeline = a directory under `webnn/image/pipelines/` plus
one registry entry; no core or UI change.
