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
detected directly rather than assumed (FR-023, FR-024).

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

Standalone VAE files (used to replace a checkpoint's VAE) come in both namings without a prefix
or folder: LDM (`decoder.up.*`, `post_quant_conv.*`; scheme `ldm-vae-file`, reusing the LDM rename
table) and diffusers (`decoder.up_blocks.*`; scheme `diffusers-vae-file`). Both are appended to
the VAE's scheme list; a full checkpoint's VAE tensors all carry `first_stage_model.`, so these
only match standalone files. The two standalone namings share a few names (`decoder.conv_in`,
`decoder.conv_out`, `post_quant_conv`).

Coverage resolution tries each scheme per component against the source's tensor index; the scheme
matching the most manifest tensors decides the component, the earlier one on ties (full → covered,
partial → mismatch). "First scheme with any match" was rejected during implementation: the shared
names would let the diffusers scheme decide (and fail) for an LDM VAE file, and vice versa.

**Rationale**: Single-file `.safetensors` (LDM naming) is how fine-tunes ship; download sources and diffusers folders on
Hugging Face use diffusers naming. A list of schemes keeps topology independent of naming (FR-031)
and makes "UNet-only" files work naturally (SC-005).

**Alternatives**: Canonical LDM naming (diffusers graph code is easier to cross-check); converting
whole files offline (requires a tool outside the browser).

## R6. Default sources and downloads

**Decision**: Pipelines declare default sources per component as `{ type: "hf", repo, revision? }`
plus the exact repo files the component needs and the scheme/layout that locates it there. SD1.5:
`text_encoder`, `unet`, `vae` from `stable-diffusion-v1-5/stable-diffusion-v1-5` (each
component's `config.json` and fp16 `.safetensors`, listed by exact path); `tokenizer` from
`openai/clip-vit-large-patch14` (`vocab.json`, `merges.txt`). Files download to
`<app>/downloads/models/<org>/<repo>/<path in repo>` as plain files (no blob store or symlinks, unlike
the HF cache). Downloads use `@huggingface/hub` (`downloadFile`/`fileDownloadInfo` for sizes, browser-
compatible) or plain `fetch` of `https://huggingface.co/<repo>/resolve/<revision>/<path>` if the
library adds weight; both stream the body into a `FileSystemWritableFileStream`. Sizes are looked
up during `importModel` only when a default source is needed, then a `confirm-download` input
request lists files and total size. The downloads folder is never scanned: coverage checks a
source's exact files by path and indexes those files directly, grouped by subfolder (no
`model_index.json` is downloaded, so the diffusers folder reader is not involved). One revision
per repo is kept.

**Rationale**: One shared download location means a component downloaded for one model is found by
every later model needing it. Writable streams commit on `close()` and discard on `abort()`, so
interrupted downloads never leave a file that looks complete. Exact file lists avoid a repo listing
call and keep partially downloaded repos from looking like models.

**Alternatives**: User-chosen folder per download (rejected: repetitive, files scattered); the HF
cache directory (rejected: symlinked blobs, hidden path, one grant per snapshot); glob file
patterns (rejected: need a repo listing request); scanning downloads as model sources (rejected: a
partial diffusers repo would appear as an incomplete model).
Risk: repository locations may move; sources live in one file per pipeline.

## R7. Tokenizer

**Decision**: Implement a minimal CLIP BPE tokenizer in TypeScript (lowercasing, regex
pre-tokenization, byte-level BPE, BOS/EOS, pad/truncate to 77). Its files are **not bundled**: the
tokenizer is a `FileComponent` (diffusers folder `tokenizer`) with two layouts holding the same
data — `vocab-merges` (`vocab.json` + `merges.txt`, as in diffusers folders) and `tokenizer-json`
(`tokenizer.json`, the Hugging Face fast-tokenizer format: `model.vocab` and `model.merges`) —
and default source `openai/clip-vit-large-patch14` (layout `vocab-merges`). Files are parsed when
the component is located (they are small) and again at `loadModel`. Truncation emits a
`prompt-truncated` warning event.

**Rationale**: Keeps the host free of model data, treats every model input uniformly, and lets a
diffusers folder be complete on its own. Every SD1.5 model uses the same CLIP tokenizer, so
single-file checkpoints share one ~1.5 MB download. Parsing when located means a broken tokenizer
is reported at import, not at load.

**Alternatives**: `@huggingface/transformers` (large, brings ONNX Runtime); bundling the files with
the host (rejected: puts model data in the host and a fetch at startup).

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
(pick file or folder → `importModel` stream rendering its input requests: choose match, confirm
downloads, pick files → component nodes in React Flow coloured by status → replace a component
with a picked file → name → add); generate view (action picker,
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

**Rationale**: Gives typed dropdowns (FR-029) without UI code per type; the same hint will serve
future catalogs (VAEs, LoRAs) without UI changes.

**Alternatives**: Plain `z.enum` with ids (no labels/descriptions); a dedicated control per type
in the UI (violates schema-only rendering).

## R15. Host interface shape and transport readiness

**Decision**: `ImageGenerationHost` as proposed by the user, with these refinements:
- `describe()` added (initialized, source kinds, device summary, catalogs).
- `initialize`, `importModel`, and `loadModel` return `AsyncIterable` of events, like
  `generate`, because they are long-running or may need user input (R18) and must report progress
  (Constitution VII). `loadModel` ends with a
  `loaded` event carrying `LoadedImageModel`.
- Cancellation: in-process, an `AbortSignal` option or the iterator's `return()`; over JSON-RPC, the
  transport maps either to a cancel notification for the request id.
- `removeModel(id)`, `respond(requestId, answer)` (R18), and `locateComponent` (replace a
  component with a picked file) added; `discover` + `download` became one `importModel(source)`
  stream that identifies, completes (downloads or asks for files), and returns a ready
  configuration.
- Generation may emit non-terminal `warning` events; the load `check` event carries precision.
- WebNN build/dispatch failures that indicate allocation failure are classified as
  `out-of-memory`, with a lower-memory supported precision in `details.suggestedPrecision`.
- Binary output (`image`) is PNG bytes (`Uint8Array`) in-process; JSON transports base64-encode
  `Uint8Array` values (one documented rule).
- Action schemas are exported with `z.toJSONSchema()` (zod v4), carrying `.meta()` hints; the UI
  renders JSON Schema only.

**Rationale**: Keeps the user's method set while satisfying progress/cancel and serializability.
Mirroring `generate`'s streaming shape for every long-running call gives one event-handling pattern.

**Alternatives**: Promise-returning `loadModel` with a separate host-wide event channel (two
patterns, harder correlation); sending zod over the wire (not serializable).

## R16. Import and detection

**Decision**: Two reader kinds, both modality-tagged (`image`):
- **File readers** by extension (`.safetensors`) → tensor index.
- **Folder readers** recognised by markers: `diffusers` (has `model_index.json`; reads its
  `_class_name` and component subfolders' `.safetensors` headers + `config.json`).

`importModel` indexes exactly the picked file or folder (FR-010); a folder no folder reader
recognises is `no-reader`. Each pipeline provides `detect(sourceIndex) → DetectResult | null`
(variant, confidence); core then computes per-component coverage via the components' naming
schemes (R5), falls back to default sources already in the app directory's downloads (R6), and
computes device compatibility. For diffusers folders, pipelines declare the `_class_name`s they
accept (SD1.5: `StableDiffusionPipeline`) and check component configs, because the class name alone
is shared (SD2 also uses `StableDiffusionPipeline`): SD1.5 needs `unet/config.json`
`cross_attention_dim` 768 and `in_channels` 4. Single files: key tensors and shapes (cross-attention
width 768, 4 latent channels). Variants come from the UNet input channels: 9 → `inpainting`, 8 →
`instruct-pix2pix` (both unsupported). Several matches → `choose` input request; the import
concerns one source, so asking does not block anything else.

**Rationale**: Per-pipeline detection keeps core model-agnostic (Principle V) and makes adding a
pipeline self-contained; metadata-only reading keeps import fast (FR-011). Importing one picked
item, never scanning, matches how users think of "adding a model".

**Alternatives**: Central hand-coded detector (couples core to models); asking the user for the
pipeline first (rejected by user); scanning user folders (discovery directories, rejected by user:
unwanted scanning, unclear where component files come from).

## R17. App directory, imports, and persistence

**Decision**: The browser host requires an app directory, obtained by `initialize()`: on first use
it emits `select-directory` (purpose `app`); the client answers with a handle from
`showDirectoryPicker({ mode: "readwrite" })`. The handle is stored in IndexedDB (handles are
structured-cloneable); in later sessions `initialize()` checks `queryPermission({ mode:
"readwrite" })` and emits `permission` when needed. The host creates `models/` and
`downloads/models/`. Model configurations are JSON files `models/<id>.json` (id = slug of the name,
de-duplicated), referencing files only by `FileLocation`.

Imported files and folders are referenced in place. Each picked handle is first tried against the
app directory with `FileSystemDirectoryHandle.resolve()` (inside → `app` location); otherwise it is
compared with stored import handles via `isSameEntry` and reuses that id on a match (overwriting
the stored handle), or gets a new UUID. Imports live in IndexedDB as `id → handle`; imports no
configuration references are dropped when `initialize` ends with `ready` and on `removeModel`
(abandoned imports and unused replacement picks would otherwise accumulate). `listModels` reads `models/`, then checks
each referenced import's permission (`needs-permission`) and file existence (`missing-files`;
unknown import id counts as missing). `loadModel` emits `permission` (target `import`) as needed.

**Rationale**: Mirrors Electron's `userData`, so a future Node host uses real paths with the same
protocol. Configurations on disk are readable, portable, and survive clearing browser data except
for the grants. No copying of multi-GB files. Only handles live in browser storage (constitution:
no weights there).

**Alternatives**: Copying imports into the app directory (doubles disk use, slow for multi-GB
files); requiring models inside the app directory (forces users to move files); discovery
directories scanned for models (previous design, rejected); OPFS (violates "model files on disk").

## R18. Input requests (elicitation)

**Decision**: Streams may emit `input-required` events carrying an `InputRequest` (`permission`,
`select-directory`, `confirm-download`, `select-files`, `choose`); the client answers with
`respond(requestId, answer)` or `{ kind: "declined" }`. The host keeps one pending request per
stream; cancelling the stream withdraws it. In the browser, `permission` answers must arrive within
a user gesture: the UI calls `respond` from the click handler and the host calls
`requestPermission` before any other `await`. Pickers are shown by the client, which passes
`handle` sources in answers. This replaces the optional `authorize(id)` method and the
client-driven retry on `permission-required`.

**Rationale**: One mechanism for every host-initiated question, usable over JSON-RPC (an event out,
a method call back), modelled on MCP elicitation. Hosts without permissions (Node) simply never
emit `permission`.

**Alternatives**: Per-purpose methods (`authorize`, `confirmDownload`; more surface, client must
know when to call them); a host-wide event channel (harder to correlate with the operation).
