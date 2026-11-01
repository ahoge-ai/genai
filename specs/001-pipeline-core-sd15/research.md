# Research: Pipeline Core with SD1.5 txt2img

Decisions resolving the plan's technical unknowns. Each: decision, rationale, alternatives.

## R1. WebNN API surface

**Decision**: Target the current WebNN spec shape: `navigator.ml.createContext({ powerPreference:
"high-performance" })`, `new MLGraphBuilder(context)`, `builder.constant(desc, buffer)`,
`builder.build(outputs)`, and tensor-based execution (`context.createTensor`, `writeTensor`,
`dispatch`, `readTensor`). Ship a minimal hand-written `webnn.d.ts` in `packages/genai` covering
only the ops used.

**Rationale**: `compute()` and `deviceType` have been removed or deprecated in the spec; the tensor/
dispatch model lets intermediate tensors (latents) stay on device across denoising steps. No stable
official TS typings exist; a narrow local declaration is easy to keep current.

**Alternatives**: A third-party typings package (unstable, would lag spec); ONNX Runtime Web with
the WebNN execution provider (violates Principle II — topology would come from ONNX files).

## R2. Capability and data-type detection

**Decision**: After creating the context, read `context.opSupportLimits()`, which reports for each
operation the data types supported for its inputs, constants, and outputs. Pipelines declare
`requirements.ops` (operation names only). The library reports missing operations and feeds the
per-op data-type support into precision resolution (R3). Absence of `navigator.ml` is reported
separately.

**Rationale**: `opSupportLimits()` is the spec mechanism for this, so hardware float support is
detected directly rather than assumed (FR-019, FR-020).

**Alternatives**: Building a probe graph per op (slow, noisy errors); no check (fails mid-load).

## R3. Precision resolution

**Decision**: Resolve a compute data type per component at load:

1. Candidates = data types every op used by the component supports (from R2), intersected with
   the pipeline's hard constraints for that component, if any.
2. Order candidates by: user override → pipeline preference → the checkpoint's own data type
   (no conversion) → smallest memory footprint.
3. Pick the first candidate reachable from the checkpoint dtype via a known conversion:
   f16→f32 and bf16→f32 (lossless), f32→f16 and bf16→f16 (lossy, range-checked). No candidate →
   capability error naming op and types tried.

Weights are converted per tensor while streaming (`Float16Array` where available, a scalar
fallback otherwise). Graph inputs/outputs use the component's compute type; JS steps convert at
the boundary. SD1.5 declares a preference `["float16", "float32"]` for memory, with no hard
constraints; the VAE decoder records a known fp16-overflow risk so it can be given a
`float32` constraint later if artifacts are observed.

**Rationale**: Matches the requirement to compare hardware support with the model's format and
convert where possible, rather than mandating fp16. Preferences keep memory reasonable on capable
hardware; fp32 remains reachable on devices without fp16.

**Alternatives**: fp16 only (excludes devices without fp16); always use the checkpoint's dtype
(fp32 checkpoints would double memory needlessly on fp16-capable hardware).

## R4. Weight streaming and memory

**Decision**: Read tensors one at a time via a `ByteSource` abstraction (`read(offset, length)`),
backed by `File.slice()` on files obtained from persisted `FileSystemFileHandle`s. Each tensor is
converted (R3) and passed to `builder.constant`, then dropped. Components build sequentially; each
builder is released after `build()`.

**Rationale**: Bounds JS-side peak memory to one tensor plus backend copies. All weights are on the
user's disk (constitution), so there is no network path during load (SC-007).

**Alternatives**: Reading whole files into `ArrayBuffer` (multi-GB allocations); caching in OPFS
(forbidden — weights never live in browser storage).

## R5. Checkpoint naming conventions and weight mapping

**Decision**: Component graph code uses **diffusers module naming** as the canonical weight names.
Each component's weight mapping is an ordered list of *name schemes*; each scheme maps checkpoint
names to canonical names. SD1.5 ships two schemes per component:

| Component | Single-file (LDM) prefix | Diffusers folder / download |
|-----------|--------------------------|----------------------------|
| Text encoder | `cond_stage_model.transformer.text_model.*` | `text_model.*` |
| UNet | `model.diffusion_model.*` (renamed + reshaped) | `*` in `unet/` file |
| VAE decoder | `first_stage_model.decoder.*`, `first_stage_model.post_quant_conv.*` | `decoder.*`, `post_quant_conv.*` in `vae/` file |

Coverage resolution tries each scheme per component against the combined tensor index of all
provided files; the first scheme with any matching tensor decides the component (full → covered,
partial → mismatch).

**Rationale**: Single-file `.safetensors` (LDM naming) is how fine-tunes ship; download sources and diffusers folders on
Hugging Face use diffusers naming. A list of schemes keeps topology independent of naming (FR-027)
and makes "UNet-only" files work naturally (SC-005).

**Alternatives**: Canonical LDM naming (diffusers graph code is easier to cross-check); converting
whole files offline (requires a tool outside the browser).

## R6. Download sources for missing components

**Decision**: Pipelines list known download sources per component as diffusers-layout file sets,
e.g. SD1.5 from the `stable-diffusion-v1-5/stable-diffusion-v1-5` Hugging Face repo
(`text_encoder/model.fp16.safetensors`, `unet/diffusion_pytorch_model.fp16.safetensors`,
`vae/diffusion_pytorch_model.fp16.safetensors`, plus `model_index.json` and component
`config.json`), each with a static byte size (verified by a dev script via `HEAD`), so discovery
needs no network. `download` streams each file
(`fetch` body → `FileSystemWritableFileStream`) into the user-chosen folder at its diffusers
relative path, so the folder becomes a discoverable diffusers-layout model (SC-005).

**Rationale**: Files end up on disk where the user wants them; writable streams commit on `close()`
and discard on `abort()`, so interrupted downloads never leave a file that looks complete.
Writing `model_index.json` makes the folder self-describing.

**Alternatives**: Range-fetching only needed tensors into memory at load (rejected — violates "no
weights in browser, files on disk" and makes loads network-dependent).
Risk: repository locations may move; URLs live in one SD1.5 file.

## R7. Tokenizer

**Decision**: Implement a minimal CLIP BPE tokenizer in TypeScript (lowercasing, regex
pre-tokenization, byte-level BPE, BOS/EOS, pad/truncate to 77) and **bundle** `vocab.json` and
`merges.txt` with the browser host as static assets. All pipeline assets are fetched by the async
factory `BrowserImageHost.create()` before the host is usable, never during load or generate, so
SC-007 holds. Truncation
emits a `prompt-truncated` warning event.

**Rationale**: ~150 lines and ~1.5 MB of static data, identical across SD1.5 fine-tunes; bundling
avoids a "missing tokenizer" step for every single-file checkpoint.

**Alternatives**: `@huggingface/transformers` (large, brings ONNX Runtime); treating the tokenizer
as a downloadable component (adds friction for no variation).

## R8. Schedulers and determinism

**Decision**: Schedulers are catalog entries implementing a common interface
(`create(config, steps) → instance` with `timesteps`, `initNoiseSigma`, `scaleInput(sample, i)`,
`step(modelOutput, i, sample, rng)`), living in `webnn/image/schedulers/` (diffusion-specific, so
image branch). Each declares the model
formulations it supports (`predictionType: epsilon | v_prediction`, and later `flow`). A pipeline
lists compatible scheduler ids and a default; the action's `scheduler` field is a `z.enum` of
those ids with a catalog hint (R14). SD1.5 ships: **Euler** (default), **Euler Ancestral**,
**DDIM**, **DPM++ 2M**. Noise comes from a seeded PRNG (xoshiro128**) with Box–Muller, passed to
`step` so ancestral samplers stay deterministic. Classifier-free guidance via a UNet graph with
static batch 2 (unconditional + conditional).

**Rationale**: Four common samplers prove interchangeability (Principle VI satisfied by real
use). Declaring formulations lets future flow-matching pipelines (Krea 2-style) offer only flow
schedulers through the same mechanism. Seeded RNG gives SC-003 determinism; it will not match
PyTorch's RNG bit-for-bit, which SC-002 does not require.

**Alternatives**: Single fixed scheduler (rejected by user); PNDM (more state, no gain at 20–30
steps); separate "sampler" and "sigma schedule" fields (deferred; Karras variants can be added as
options).

## R9. Shapes and size constraints

**Decision**: Pipelines declare a shape constraint computed from model config. For SD1.5:
`multipleOf = vae_scale_factor (8) × 2^(down_blocks − 1) (=8) = 64`, `min = 256`, `max = 1024`
(practical memory/quality bound), default 512×512. Width/height schema fields are
`z.number().int().multipleOf(64).min(256).max(1024).default(512)`.

Graph shapes for a W×H request (latent `h = H/8`, `w = W/8`), in compute type `T`:

| Component | Inputs | Outputs | Shape-dependent |
|-----------|--------|---------|-----------------|
| Text encoder | `input_ids` int32 [1,77] | `hidden_states` T [1,77,768] | No |
| UNet | `sample` T [2,4,h,w], `timestep` T [1], `encoder_hidden_states` T [2,77,768] | `noise_pred` T [2,4,h,w] | Yes |
| VAE decoder | `latent` T [1,4,h,w] | `image` T [1,3,H,W] | Yes |

Text encoding runs once each for prompt and negative prompt (two dispatches, concatenated in JS).
Latent scaling (0.18215) and image post-processing are JS steps.

## R10. Layer library and op gaps

**Decision**: A modality-neutral `nn` module of graph-building helpers: `linear`, `conv2d`,
`groupNorm`, `layerNorm`, `attention`, `geglu`, `silu`, `quickGelu`, `upsampleNearest2x`,
`timestepEmbedding`. Group normalization is composed as reshape → `layerNormalization` over the
group axes → reshape → scale/bias (WebNN has no group-norm op).

**Rationale**: Shared by SD1.5 and later DiT/video pipelines (Principle V) while only containing
what SD1.5 uses now (Principle VI).

## R11. UI architecture

**Decision**: gen-ui depends only on `ImageGenerationHost` (protocol layer), instantiating the
browser host in-process. Views: model list (availability, load/unload, remove); "Add model" flow
(pick file or folder → discover → choose match → component nodes in React Flow coloured by status
→ complete missing via download-to-folder or pick files → add); generate view (action picker,
`SchemaForm` rendering JSON Schema + hints via Mantine, progress, cancel, output by `kind` hint,
save). Host runs on the main thread with cooperative yielding.

**Rationale**: Host-only dependency keeps the UI usable against future remote hosts; rendering
from JSON Schema (not zod) is what a remote client would receive.

**Alternatives**: Web Worker host (deferred until jank is measured; the interface is already
message-friendly).

## R12. Testing

**Decision**: Vitest. Node unit tests for pure logic: safetensors and diffusers-folder readers
(against in-memory fakes of file/directory handles), detection, coverage, naming schemes,
precision resolution, conversions, tokenizer, schedulers, PRNG, task-contract rules, JSON Schema
export, and **protocol round-trip tests** (every method's request/response/events through
`JSON.stringify`/`parse` with binary encoding — SC-008). Vitest browser mode (Playwright Chromium
with WebNN) for `nn` helpers and the fixture pipeline end-to-end; skipped when WebNN is
unavailable. SD1.5 end-to-end is manual via [quickstart.md](./quickstart.md).

## R13. Rebuilding for a new size

**Decision**: Components declare whether they are shape-dependent. On a size change, only those
are rebuilt; weights are re-streamed from the model's files on disk (no user action). Where the
browser supports constant `MLTensor`s reusable across graph builds, weights are uploaded once and
rebound instead of re-read. Only the last-built size is kept.

**Rationale**: WebNN copies constants into each built graph, so a rebuild needs the weights again;
the files are local, so re-reading is safe and needs no consent.

**Risk**: A UNet rebuild re-reads ~1.7 GB (fp16) from disk; expect several seconds to tens of
seconds per size change without constant-tensor reuse.

## R14. Catalog-backed choice fields

**Decision**: `FieldMeta` gains `catalog?: string` (e.g. `"scheduler"`). Hosts return catalogs
from `describe()` (`{ scheduler: [{ id, label, description }] }`). gen-ui renders a catalog-backed
enum as a dropdown showing labels and descriptions; the enum in the action's JSON Schema remains
the source of valid values (only compatible schedulers). A Node host would return its own scheduler
catalog with the same ids where equivalent.

**Rationale**: Gives typed dropdowns (FR-025) without UI code per type; the same hint will serve
future catalogs (VAEs, LoRAs) without UI changes.

**Alternatives**: Plain `z.enum` with ids (no labels/descriptions); a dedicated control per type
in the UI (violates schema-only rendering).

## R15. Host interface shape and transport readiness

**Decision**: `ImageGenerationHost` as proposed by the user, with these refinements:
- `describe()` added (source kinds, device summary, catalogs).
- `loadModel` and the new `download` return `AsyncIterable` of events, like `generate`, because
  both are long-running and must report progress (Constitution VII). `loadModel` ends with a
  `loaded` event carrying `LoadedImageModel`.
- Cancellation: in-process, an `AbortSignal` option or the iterator's `return()`; over JSON-RPC, the
  transport maps either to a cancel notification for the request id.
- `removeModel(id)` and optional `authorize(id)` added (FR-018); `discover` takes `CallOptions`
  for cancellation.
- Generation may emit non-terminal `warning` events; the load `check` event carries precision.
- WebNN build/dispatch failures that indicate allocation failure are classified as
  `out-of-memory`, with a lower-memory supported precision in `details.suggestedPrecision`.
- Binary output (`image`) is PNG bytes (`Uint8Array`) in-process; JSON transports base64-encode
  `Uint8Array` values (one documented rule).
- Action schemas are exported with `z.toJSONSchema()` (zod v4), carrying `.meta()` hints; the UI
  renders JSON Schema only.

**Rationale**: Keeps the user's method set while satisfying progress/cancel and serializability.
Mirroring `generate`'s streaming shape for load and download gives one event-handling pattern.

**Alternatives**: Promise-returning `loadModel` with a separate host-wide event channel (two
patterns, harder correlation); sending zod over the wire (not serializable).

## R16. Discovery

**Decision**: Two reader kinds, both modality-tagged (`image`):
- **File readers** by extension (`.safetensors`) → tensor index.
- **Folder readers** recognised by markers: `diffusers` (has `model_index.json`; reads its
  `_class_name` and component subfolders' `.safetensors` headers + `config.json`). A folder no
  folder reader recognises is treated as the set of model files directly inside it.

Each pipeline provides `detect(sourceIndex) → DetectResult | null` (variant, confidence); core
then computes per-component coverage via the components' naming schemes (R5), attaches downloads,
and computes device compatibility. For diffusers
folders, pipelines also declare the `_class_name`s they accept (SD1.5: `StableDiffusionPipeline`).
SD1.5 detection checks key tensors and shapes (cross-attention width 768, 4 latent channels) and
reports variants (9-channel → `inpainting`, unsupported). `discover` returns every match from every
pipeline; device compatibility (R2/R3, from headers) is attached to each.

**Rationale**: Per-pipeline detection keeps core model-agnostic (Principle V) and makes adding a
pipeline self-contained; headers-only reading keeps discovery fast (FR-009).

**Alternatives**: Central hand-coded detector (couples core to models); asking the user for the
pipeline first (rejected by user).

## R17. Persistence and file access

**Decision**: Model entries (configuration, action descriptors, and the `FileSystemHandle`s for
each location) are stored in IndexedDB (handles are structured-cloneable). On `listModels`, the
host checks `queryPermission` per handle → `available` / `needs-permission`, and verifies files
still exist → `missing-files`. Re-granting needs `requestPermission` from a user gesture, so the
browser host implements the optional protocol method `authorize(id)` (advertised via
`describe().capabilities.authorize`), which the UI calls from a click handler; `loadModel` on a
`needs-permission` entry fails with `permission-required`.

**Rationale**: Handles, not weights, are persisted (constitution). Making re-authorization an
optional, advertised protocol method keeps the UI on the interface only (Constitution I) while
hosts without the concept simply omit it.

**Alternatives**: Session-only entries (rejected by user); storing file paths (not available in
browsers).
