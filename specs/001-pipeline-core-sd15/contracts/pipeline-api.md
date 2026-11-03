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
  sources?: ComponentSource[];                   // default sources, tried in order
  ops: string[];                                 // WebNN ops used
  shapeDependent: boolean;
  precision?: { prefer?: MLOperandDataType[]; require?: MLOperandDataType[]; reason?: string };
  build(builder: MLGraphBuilder, inputs: Record<I, MLOperand>,
        w: (name: string) => MLOperand, env: BuildEnv): Record<O, MLOperand>;
}

function defineComponent<I extends string, O extends string>(c: Component<I, O>): Component<I, O>;

// Where to get a component when the model's own source lacks it. Files are repo-relative;
// `scheme` is the naming scheme / layout that locates the component in the downloaded folder.
interface ComponentSource { source: DefaultSource; files: string[]; scheme: string }   // DefaultSource: protocol

// Non-graph component made of plain files (e.g. a tokenizer's vocabulary). Parsed when located
// (import, locateComponent, addModel) and again at load.
interface FileComponent<T = unknown> {
  id: string;
  label: string;
  folder?: string;                               // diffusers subfolder, e.g. "tokenizer"
  layouts: { id: string; files: string[] }[];   // relative to the folder; first complete layout wins
  sources?: ComponentSource[];                   // scheme = layout id, files relative to repo root
  parse(files: Record<string, Blob>, layout: string): Promise<T>;   // keyed by layout file; throw → mismatch
}

function defineFileComponent<T>(c: FileComponent<T>): FileComponent<T>;
```

SD1.5 sources (exact files; scheme `diffusers`): `text_encoder` →
`stable-diffusion-v1-5/stable-diffusion-v1-5` `text_encoder/config.json`,
`text_encoder/model.fp16.safetensors`; `unet` → `unet/config.json`,
`unet/diffusion_pytorch_model.fp16.safetensors`; `vae` → `vae/config.json`,
`vae/diffusion_pytorch_model.fp16.safetensors`. `tokenizer` (folder `tokenizer`, layouts
`vocab-merges`: `vocab.json` + `merges.txt`, and `tokenizer-json`: `tokenizer.json`) →
`openai/clip-vit-large-patch14` `vocab.json`, `merges.txt` (layout `vocab-merges`).

## Pipelines

```ts
interface Range { multipleOf: number; min: number; max: number; default: number }
interface ShapeConstraint { width: Range; height: Range; frames?: Range }

interface ImagePipelineDefinition {
  id: string;
  name: string;
  components: Component[];
  files?: FileComponent[];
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

`SourceIndex` (weights-api.md) is the metadata-only view of one imported source. Detection reads
tensor names and shapes for single files, and `className` plus component `config.json`s (e.g.
`unet/config.json` `in_channels`, `cross_attention_dim`) for diffusers folders. After `detect`,
core computes per-component coverage from `mapping` (or `layouts`), falls back to each component's
`sources` already present in the app directory's downloads, asks to download or for files for
components still missing, and computes device compatibility — pipelines do not do this
themselves. A model offers all of its pipeline's actions; actions will declare required components
and variants when a pipeline first has an action not every model can run (e.g. dedicated
inpainting).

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
  file<T>(componentId: string): T;     // parsed FileComponent value, read from disk at loadModel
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
