---

description: "Task list for Image Generation Host with SD1.5 txt2img"
---

# Tasks: Image Generation Host with SD1.5 txt2img

**Input**: Design documents from `/specs/001-pipeline-core-sd15/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md

**Tests**: Included where the plan (R12) and spec (SC-008) call for them: Node unit tests for pure
logic, protocol round-trip tests, and browser tests for WebNN graphs. SD1.5 end-to-end is manual
(quickstart.md).

**Organization**: Grouped by user story. Paths: library `packages/genai/`, UI `apps/gen-ui/`.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: User story from spec.md (US1–US6)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Package layout, dependencies, test tooling

- [X] T001 Add `zod` (v4) dependency and `vitest`, `@vitest/browser`, `playwright` dev dependencies to packages/genai/package.json; add `test` and `test:browser` scripts
- [X] T002 Replace the `./image` export with `./protocol` → `./src/protocol/index.ts` and `./webnn` → `./src/webnn/index.ts` in packages/genai/package.json; update packages/genai/src/index.ts to re-export protocol only
- [X] T003 Move packages/genai/src/image/ stub into packages/genai/src/webnn/image/ (pipeline.ts, pipelines/sd15/index.ts), deleting the old files
- [X] T004 [P] Add `"lib": ["ES2022", "DOM", "DOM.Iterable"]` and Vitest types to packages/genai/tsconfig.json
- [X] T005 [P] Create packages/genai/vitest.config.ts (Node env, `tests/unit/**`) and packages/genai/vitest.browser.config.ts (Playwright Chromium with `--enable-features=WebMachineLearningNeuralNetwork`, `tests/browser/**`)
- [X] T006 [P] Add `test` script to root package.json running `pnpm -r test`
- [X] T007 Update apps/gen-ui/src/App.tsx to remove the `@ahoge/genai/image` import (placeholder shell) so `pnpm typecheck` passes after T002–T003

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Protocol, browser-host core, and UI plumbing needed by every story

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

### Protocol (`@ahoge/genai/protocol`)

- [X] T008 [P] Define all wire types and the `ImageGenerationHost` interface exactly as in contracts/host-protocol.md in packages/genai/src/protocol/image-host.ts
- [X] T009 [P] Define `ErrorCode` union, `HostError` class (code, message, details) and `isHostError` in packages/genai/src/protocol/errors.ts
- [X] T010 [P] Define `FieldMeta` (`label`, `description`, `control`, `catalog`, `step`, `group`, `order`) and `OutputMeta` (`kind: "image" | "video"`) in packages/genai/src/protocol/schema-meta.ts
- [X] T011 Implement `defineTask`, `implementTask` (`restrict` must accept a subset of base values, checked via representative values; `extend` keys colliding with base keys → `TypeError` and compile-time error) and `toActionSchema` (wraps `z.toJSONSchema`, `Uint8Array` → `{ type: "string", contentEncoding: "base64" }`) in packages/genai/src/protocol/tasks/task.ts
- [X] T012 Define the base txt2img contract (fields, limits, defaults, meta, PNG output) per contracts/txt2img-task.md in packages/genai/src/protocol/tasks/txt2img.ts
- [X] T013 [P] Implement JSON wire codec (`encodeWire`/`decodeWire`: `Uint8Array` ↔ `{ $bytes: base64 }`; `encodeWire` throws a typed error on `handle` sources) in packages/genai/src/protocol/wire.ts
- [X] T014 Export protocol modules from packages/genai/src/protocol/index.ts
- [X] T015 [P] Unit tests for task rules (extend collision, restrict subset/non-subset, JSON Schema contains meta and base64 encoding) in packages/genai/tests/unit/protocol/task.test.ts

### Browser host core — WebNN and runtime

- [X] T016 [P] Write minimal WebNN declarations (`navigator.ml`, `MLContext` incl. `opSupportLimits`, `createTensor`, `writeTensor`, `readTensor`, `dispatch`; `MLGraphBuilder` ops used by `nn`; `MLOperand`, `MLTensor`, `MLOperandDataType`) in packages/genai/src/webnn/core/webnn/webnn.d.ts
- [X] T017 Implement `createContext()` (`powerPreference: "high-performance"`, `no-webnn` when absent) and `opDataTypes(context)` mapping `opSupportLimits()` to op → supported input data types in packages/genai/src/webnn/core/webnn/context.ts
- [X] T018 [P] Implement event-stream helpers (non-terminal `warning` support included) (`eventStream` producing `AsyncIterable` from a producer with `AbortSignal`, cancel on `return()`, exactly one terminal/error event) in packages/genai/src/webnn/core/runtime/stream.ts
- [X] T019 [P] Implement seeded PRNG (xoshiro128**) with `nextFloat` and Box–Muller `normal()` and `fillNormal(Float32Array)` in packages/genai/src/webnn/core/runtime/rng.ts
- [X] T020 [P] Implement cooperative `yieldToEventLoop()` and `throwIfAborted(signal)` (→ `HostError("aborted")`) in packages/genai/src/webnn/core/runtime/scheduling.ts

### Browser host core — weights

- [X] T021 [P] Implement `ByteSource` and `fileSource(handle)` using `File.slice` per contracts/weights-api.md in packages/genai/src/webnn/core/weights/byte-source.ts
- [X] T022 [P] Implement `.safetensors` `FileReader` (8-byte LE header length, JSON header, skip `__metadata__`, absolute offsets, dtype mapping F16/F32/BF16/I32/I64; `corrupt-file` on bad length, invalid JSON, or offsets past size) in packages/genai/src/webnn/core/weights/readers/safetensors.ts
- [X] T023 Implement reader registry (`registerReader`, modality-tagged file/folder readers) and `indexSources(sources, "image")` (folder → first recognising folder reader, else direct child files; file → reader by extension, `no-reader` otherwise) in packages/genai/src/webnn/core/weights/readers/index.ts
- [X] T024 [P] Implement `NameScheme` type and helpers (`prefixScheme(prefix, folder?)`, `renameScheme(table)`) in packages/genai/src/webnn/core/weights/naming.ts
- [X] T025 Implement `resolveCoverage(component, index)` per data-model.md coverage rules ("first naming scheme matching ≥1 tensor decides"; all manifest tensors with compatible shape → `located`; else `mismatch`; two sources → `conflict`; none → `missing` with `downloads`) in packages/genai/src/webnn/core/weights/coverage.ts
- [X] T026 [P] Implement `convert(data, from, to)` (f16↔f32, bf16→f32, bf16→f16; f32→f16 clamps to ±65504 and counts overflows; `Float16Array` when available, scalar fallback) in packages/genai/src/webnn/core/weights/convert.ts
- [X] T027 Implement `resolvePrecision(component, entries, opDataTypes, override?)` (candidates = types supported by all component ops ∩ `require`; order override → `prefer` → checkpoint dtype → smallest; first reachable by known conversion; else `no-precision`) in packages/genai/src/webnn/core/weights/precision.ts
- [X] T028 Implement component loader (sequential per component: read tensor → transform → convert → `builder.constant` → `component.build` → `builder.build`; byte progress events; at most one tensor in JS memory; `throwIfAborted` between tensors) in packages/genai/src/webnn/core/weights/loader.ts
- [X] T029 [P] Unit tests for safetensors reader (valid, truncated, bad JSON, offsets past size) using in-memory `ByteSource` in packages/genai/tests/unit/weights/safetensors.test.ts
- [X] T030 [P] Unit tests for coverage (located, mismatch with missing/mismatched lists, conflict, missing) in packages/genai/tests/unit/weights/coverage.test.ts
- [X] T031 [P] Unit tests for `convert` and `resolvePrecision` (fp16 supported/unsupported, override, `require`, no reachable precision) in packages/genai/tests/unit/weights/precision.test.ts
- [X] T032 [P] Fake `FileSystemFileHandle`/`FileSystemDirectoryHandle` test helpers (in-memory files, permissions) in packages/genai/tests/helpers/fs-handles.ts

### Browser host core — graph helpers

- [X] T033 [P] Implement `nn` helpers: `linear`, `conv2d`, `groupNorm` (reshape → `layerNormalization` over group axes → reshape → scale/bias), `layerNorm`, `silu`, `quickGelu`, `geglu`, `attention` (q/k/v matmul, softmax, optional causal mask), `upsampleNearest2x`, `timestepEmbedding` in packages/genai/src/webnn/core/nn/index.ts
- [X] T034 [P] Browser tests for `nn` helpers against hand-computed small tensors (skip when WebNN unavailable) in packages/genai/tests/browser/nn.test.ts

### Browser host core — pipelines, schedulers, host

- [X] T035 Implement `defineComponent`, `defineAction`, `defineImagePipeline` with definition-time checks (unique component ids, scheduler ids exist and support `predictionType`, task rules) and `ActionContext` per contracts/pipeline-api.md in packages/genai/src/webnn/image/pipeline.ts
- [X] T036 [P] Implement `sizeFields(constraint)` (`z.number().int().multipleOf().min().max().default()` with `control: "slider"` and `step` = `multipleOf`) in packages/genai/src/webnn/image/shape.ts
- [X] T037 [P] Define `Scheduler`/`SchedulerInstance` interfaces, `NoiseScheduleConfig` (scaled-linear betas, 1000 train steps), catalog array, and `schedulerField()` (`z.enum(...).default().meta({ control: "select", catalog: "scheduler" })`) in packages/genai/src/webnn/image/schedulers/index.ts
- [X] T038 [P] Implement Euler discrete scheduler in packages/genai/src/webnn/image/schedulers/euler.ts
- [X] T039 [P] Unit tests for Euler (timesteps/sigmas match reference values for 25 steps; deterministic step) in packages/genai/tests/unit/schedulers/euler.test.ts
- [X] T040 Create empty pipeline registry in packages/genai/src/webnn/image/registry.ts
- [X] T041 Implement in-memory model store (entries by id, stable ids) behind a `ModelStore` interface in packages/genai/src/webnn/store.ts
- [X] T042 Implement `BrowserImageHost` skeleton: async factory `BrowserImageHost.create()` that fetches all registered pipelines' assets before returning (so no method, including `loadModel`, can hit the network), `describe()` (source kinds `["handle"]`, device summary, scheduler catalog, pipelines, `capabilities: { authorize: false }` until T081), `discover(source, { signal })` (cancellable; indexSources → each pipeline's `detect` → coverage → compatibility via R2/R3, headers only), `addModel()` (re-verify; reject `incomplete`/`mismatch`/`conflict`), `listModels()`, `removeModel()`, `loadModel()` (stream: `check` event carrying `precision` per component → per-component read/convert/build → `loaded`), `unloadModel()` (cancel running generation first), `generate()` (`not-loaded`, validate → `invalid-input`, run action, forward `ctx.warn` as `warning` events, PNG output) in packages/genai/src/webnn/host.ts
- [X] T043 Implement PNG encoding (`OffscreenCanvas.convertToBlob({ type: "image/png" })` → `Uint8Array`) used by `ActionContext.encodePng` in packages/genai/src/webnn/core/runtime/png.ts
- [X] T044 Export host, registry, and pipeline-author API from packages/genai/src/webnn/index.ts
- [X] T045 [P] Protocol round-trip tests: every method's request, response, and event types (including `warning` events and `check` events with `precision`), built with `path`/`url` sources, pass `decodeWire(JSON.parse(JSON.stringify(encodeWire(x))))` deep-equal; `encodeWire` throws a typed error for `handle` sources (SC-008) in packages/genai/tests/unit/protocol/round-trip.test.ts

### UI plumbing

- [X] T046 [P] Create host instance module (only file importing `@ahoge/genai/webnn`; exports `host: ImageGenerationHost`) in apps/gen-ui/src/host.ts
- [X] T047 [P] Implement `useHostStream` hook (consume `AsyncIterable` events, latest progress, accumulated `warning` events, terminal value, error, cancel via `AbortController`) in apps/gen-ui/src/hooks/useHostStream.ts
- [X] T048 [P] Implement `SchemaForm` rendering JSON Schema subset (`string`, `number`/`integer` with `minimum`/`maximum`/`multipleOf`, `boolean`, `enum`, `const`, `default`) with FieldMeta controls via Mantine, catalog-backed enums as dropdowns with labels/descriptions from `describe().catalogs`, inline validation, "unsupported field" placeholder in apps/gen-ui/src/components/SchemaForm.tsx
- [X] T049 Build App shell layout (header with host/device status from `describe()`, model list pane, main pane) in apps/gen-ui/src/App.tsx

**Checkpoint**: Foundation ready — host compiles with no pipelines; round-trip and unit tests pass

---

## Phase 3: User Story 1 - Discover, add, and generate with an SD1.5 model (Priority: P1) 🎯 MVP

**Goal**: Single-file SD1.5 checkpoint → discover → add → load → txt2img → image, on-device

**Independent Test**: quickstart.md scenarios 4–11 and 20

### SD1.5 pipeline

- [ ] T050 [P] [US1] Define SD1.5 config constants (CLIP-L text config, UNet block config, VAE config, `vae_scale_factor` 8, shape constraint `multipleOf 64, min 256, max 1024, default 512`, latent scale 0.18215, `predictionType: "epsilon"`) in packages/genai/src/webnn/image/pipelines/sd15/config.ts
- [ ] T051 [P] [US1] Implement CLIP BPE tokenizer (lowercase, regex pre-tokenize, byte-level BPE, BOS/EOS, pad/truncate to 77, return `{ ids, truncated, tokens }`) in packages/genai/src/webnn/image/pipelines/sd15/tokenizer.ts
- [ ] T052 [P] [US1] Bundle CLIP `vocab.json` and `merges.txt` as pipeline assets in packages/genai/src/webnn/image/pipelines/sd15/assets/ (fetched by T042's `BrowserImageHost.create()`, never during load/generate — SC-007)
- [ ] T053 [P] [US1] Unit tests for tokenizer against known CLIP token ids for sample prompts in packages/genai/tests/unit/sd15/tokenizer.test.ts
- [ ] T054 [P] [US1] Implement text encoder component (diffusers canonical names; `input_ids` int32 [1,77] → `hidden_states` [1,77,768]; quickGelu; causal mask; not shape-dependent) in packages/genai/src/webnn/image/pipelines/sd15/text-encoder.ts
- [ ] T055 [P] [US1] Implement UNet component (diffusers canonical names; `sample` [2,4,h,w], `timestep` [1], `encoder_hidden_states` [2,77,768] → `noise_pred`; shape-dependent) in packages/genai/src/webnn/image/pipelines/sd15/unet.ts
- [ ] T056 [P] [US1] Implement VAE decoder component (incl. `post_quant_conv`; `latent` [1,4,h,w] → `image` [1,3,H,W]; shape-dependent; records fp16-overflow note) in packages/genai/src/webnn/image/pipelines/sd15/vae.ts
- [ ] T057 [US1] Implement naming schemes per research R5: `ldm-single-file` (prefixes `cond_stage_model.transformer.text_model.`, `model.diffusion_model.` with LDM→diffusers rename table and 1×1-conv→linear reshapes, `first_stage_model.decoder.`/`first_stage_model.post_quant_conv.`) and `diffusers` (folders `text_encoder`, `unet`, `vae`) in packages/genai/src/webnn/image/pipelines/sd15/mapping.ts
- [ ] T058 [P] [US1] Unit tests for SD1.5 mapping: every UNet/VAE/text-encoder manifest name is produced from a real LDM key list fixture in packages/genai/tests/unit/sd15/mapping.test.ts
- [ ] T059 [US1] Implement SD1.5 `detect` (key tensors present, cross-attention width 768, 4 latent channels; 9-channel → variant `inpainting` unsupported) in packages/genai/src/webnn/image/pipelines/sd15/detect.ts
- [ ] T060 [US1] Implement txt2img action (`implementTask` with `sizeFields` and `schedulerField`; run: `ensureShape` → tokenize ×2 (`ctx.warn("prompt-truncated", …)` when truncated) → text encoder ×2 → seeded noise × `initNoiseSigma` → scheduler loop with batch-2 UNet + CFG + progress → /0.18215 → VAE → RGBA → `encodePng`) in packages/genai/src/webnn/image/pipelines/sd15/txt2img.ts
- [ ] T061 [US1] Assemble SD1.5 pipeline (`defineImagePipeline`, required ops, schedulers `{ compatible: [...], default: "euler" }`, `diffusersClassNames: ["StableDiffusionPipeline"]`) in packages/genai/src/webnn/image/pipelines/sd15/index.ts and register it in packages/genai/src/webnn/image/registry.ts
- [X] T062 [P] [US1] Implement Euler Ancestral scheduler in packages/genai/src/webnn/image/schedulers/euler-ancestral.ts
- [X] T063 [P] [US1] Implement DDIM scheduler (eta 0) in packages/genai/src/webnn/image/schedulers/ddim.ts
- [X] T064 [P] [US1] Implement DPM++ 2M scheduler in packages/genai/src/webnn/image/schedulers/dpmpp-2m.ts
- [ ] T065 [US1] Implement shape rebuild in `ActionContext.ensureShape` (rebuild only shape-dependent components, re-stream weights from configured handles, emit `rebuild` progress; reuse constant `MLTensor`s when feature-detected) in packages/genai/src/webnn/host.ts

### UI

- [ ] T066 [P] [US1] Implement `AddModel` flow for complete models (pick file via `showOpenFilePicker`, `discover`, show result with name field, Add) in apps/gen-ui/src/components/AddModel.tsx
- [ ] T067 [P] [US1] Implement `ComponentGraph` (React Flow nodes per component coloured by status located/missing/mismatch/conflict, edges in pipeline order) in apps/gen-ui/src/components/ComponentGraph.tsx
- [ ] T068 [P] [US1] Implement `ModelList` (entries, availability badge, Load/Unload with progress and per-component precision, Remove) in apps/gen-ui/src/components/ModelList.tsx
- [ ] T069 [P] [US1] Implement `GenerateView` (action picker from `entry.actions`, `SchemaForm`, Generate, staged progress, Cancel, warnings shown as inline notices e.g. "Prompt truncated to 77 tokens") in apps/gen-ui/src/components/GenerateView.tsx
- [ ] T070 [P] [US1] Implement `OutputView` (render by output `kind`; image from PNG bytes via object URL; Save) in apps/gen-ui/src/components/OutputView.tsx
- [ ] T071 [US1] Wire AddModel, ModelList, GenerateView, OutputView into apps/gen-ui/src/App.tsx

**Checkpoint**: MVP — SD1.5 single-file checkpoint generates images end-to-end

---

## Phase 4: User Story 2 - Complete an incomplete model (Priority: P2)

**Goal**: Missing components completed by download-to-folder or existing files; diffusers folders discoverable

**Independent Test**: quickstart.md scenarios 12–15

- [ ] T072 [P] [US2] Implement diffusers `FolderReader` (`recognises`: has `model_index.json`; `open`: `_class_name`, per-subfolder `config.json` and `.safetensors` headers, prefer `*.fp16.safetensors` when both exist) in packages/genai/src/webnn/core/weights/readers/diffusers.ts and register it
- [ ] T073 [P] [US2] Unit tests for diffusers folder reader and plain-folder fallback using fake directory handles in packages/genai/tests/unit/weights/diffusers.test.ts
- [ ] T074 [US2] Make `detect`/discovery honour `diffusersClassNames` for folder indexes in packages/genai/src/webnn/host.ts
- [ ] T075 [P] [US2] Declare SD1.5 `downloads` per component (HF `stable-diffusion-v1-5/stable-diffusion-v1-5` fp16 files + `model_index.json` + component `config.json`, relative diffusers paths, static `bytes` per file so discovery makes no network requests; add a dev script that verifies sizes via `HEAD`) in packages/genai/src/webnn/image/pipelines/sd15/sources.ts
- [ ] T076 [US2] Implement `download(request)` (check folder write permission before writing → `permission-required` with `details.path`; stream `fetch` body into `FileSystemWritableFileStream` per file at its relative path; `abort()` on cancel/failure so no partial file; progress events; `done` with locations; `download-failed`/`write-failed`, e.g. disk full mid-write) in packages/genai/src/webnn/download.ts and expose via host.ts
- [ ] T077 [US2] Support multi-source `discover([...])` combining original and extra files into one candidate set in packages/genai/src/webnn/host.ts
- [ ] T078 [US2] Extend `AddModel` for incomplete results: missing components with download options and sizes, "Download to folder…" (`showDirectoryPicker`, progress, cancel), "Use existing files…" (re-discover with extra files), Add disabled until complete, folder picking for discovery in apps/gen-ui/src/components/AddModel.tsx

**Checkpoint**: UNet-only file completes via download; resulting folder discovers as complete

---

## Phase 5: User Story 3 - Model list persists across sessions (Priority: P2)

**Goal**: Entries and handles persist in IndexedDB; access re-grant; missing-file detection

**Independent Test**: quickstart.md scenarios 17–18

- [ ] T079 [US3] Implement IndexedDB `ModelStore` (entries + `FileSystemHandle`s; never weights) replacing the in-memory store as default in packages/genai/src/webnn/store.ts
- [ ] T080 [US3] Compute availability in `listModels` (`queryPermission` → `needs-permission`; missing handles → `missing-files` with names) and fail `loadModel` with `permission-required` / `missing-files` in packages/genai/src/webnn/host.ts
- [ ] T081 [US3] Implement the optional protocol method `authorize(id)` (calls `requestPermission` on each handle; must run in a user gesture) and set `describe().capabilities.authorize = true` in packages/genai/src/webnn/host.ts
- [ ] T082 [US3] Show availability states in `ModelList`: for `needs-permission` entries (when `describe().capabilities.authorize`), the Load click handler calls `host.authorize(id)` then `loadModel(id)` in the same user gesture; a `permission-required` load error shows a "Grant access" button doing the same; missing-file names with Remove in apps/gen-ui/src/components/ModelList.tsx
- [ ] T083 [P] [US3] Unit tests for availability computation with fake handles and a fake IndexedDB (`fake-indexeddb` dev dependency) in packages/genai/tests/unit/host/persistence.test.ts

**Checkpoint**: Models survive reload and load after re-granting access

---

## Phase 6: User Story 4 - Ambiguous or unrecognised models (Priority: P3)

**Goal**: Multiple matches → user chooses; no match → reason; unsupported variant named

**Independent Test**: quickstart.md scenarios 3 and 16

- [ ] T084 [US4] Return a structured empty result reason (`no-reader` vs `no-match`) from `discover` (e.g. via `HostError` details when zero matches) in packages/genai/src/webnn/host.ts
- [ ] T085 [US4] Add match chooser (several results → choose one before completing/adding), no-match message, and unsupported-variant display to apps/gen-ui/src/components/AddModel.tsx
- [ ] T086 [P] [US4] Unit tests for discovery with zero, one, and multiple pipeline matches and an unsupported variant using stub pipelines in packages/genai/tests/unit/host/discover.test.ts

---

## Phase 7: User Story 5 - Add a pipeline without changing core or UI (Priority: P3)

**Goal**: Fixture pipelines discovered and usable with zero core/UI edits

**Independent Test**: quickstart.md scenarios 2–3

- [ ] T087 [P] [US5] Create fixture model files `test-pattern.safetensors` (tensors under `test_pattern.field.*` and `test_pattern.colorize.*`) and `test-pattern-field-only.safetensors` with a generator script in packages/genai/tests/fixtures/make-test-pattern.ts
- [ ] T088 [US5] Implement `test-pattern` pipeline (components `field`, `colorize`; `sizeFields` multipleOf 16, 32–128, default 64; `extend` `pattern` enum; no scheduler; `detect` on `test_pattern.` prefix; downloads pointing at the dev-server fixture URL) in packages/genai/src/webnn/image/pipelines/test-pattern/index.ts
- [ ] T089 [US5] Implement `test-pattern-alt` pipeline that also detects the fixture file (for multiple matches) in packages/genai/src/webnn/image/pipelines/test-pattern/alt.ts
- [ ] T090 [US5] Register both fixture pipelines in packages/genai/src/webnn/image/registry.ts (only these lines change outside the pipeline directory)
- [ ] T091 [P] [US5] Browser test: discover → add → load → generate the fixture via `BrowserImageHost` and assert PNG output dimensions in packages/genai/tests/browser/test-pattern.test.ts
- [ ] T092 [P] [US5] Serve packages/genai/tests/fixtures/ as static files from the gen-ui dev server (Vite `publicDir` or middleware) in apps/gen-ui/vite.config.ts

---

## Phase 8: User Story 6 - Clear failure on unsupported hardware (Priority: P3)

**Goal**: Unmet requirements reported before any tensor data is read

**Independent Test**: quickstart.md scenarios 1 and 1b

- [ ] T093 [US6] Ensure `describe()` reports `device.available: false` with reason when `navigator.ml` is missing, and `discover` attaches `compatibility` (missing ops, reachable precisions) without reading tensor data; support a dev-only `stubMissingOp` host option (set by gen-ui from the `?stubMissingOp=<op>` query param) that removes an op from the reported support, for quickstart scenario 1b, in packages/genai/src/webnn/host.ts
- [ ] T094 [US6] Show device-unavailable banner from `describe()` and per-result compatibility (missing ops, precisions) in apps/gen-ui/src/App.tsx and apps/gen-ui/src/components/AddModel.tsx
- [ ] T095 [P] [US6] Unit tests: `loadModel` emits `unsupported`/`no-precision` before any `ByteSource.read` beyond headers (spy) in packages/genai/tests/unit/host/capability.test.ts
- [ ] T096 [US6] Implement `classifyWebnnError(err, context)` mapping WebNN build/dispatch/tensor allocation failures to `out-of-memory` (with `details.suggestedPrecision` when a lower-memory supported precision exists) and use it in the loader, `ensureShape`, and `generate` in packages/genai/src/webnn/errors.ts
- [ ] T097 [US6] Show `out-of-memory` errors with the suggested precision and add a precision override selector to Load in apps/gen-ui/src/components/ModelList.tsx

---

## Phase 9: Polish & Cross-Cutting Concerns

- [ ] T098 [P] Add re-authorization (`authorize`), download folder, and fixture usage notes to README.md
- [ ] T099 Measure main-thread jank during fp32→fp16 conversion and record whether a Worker host is warranted in specs/001-pipeline-core-sd15/research.md (R11)
- [ ] T100 Run `pnpm typecheck` and `pnpm test` across the workspace and fix failures
- [ ] T101 Run all quickstart.md manual scenarios and record results/timings (SC-001, SC-002) in specs/001-pipeline-core-sd15/quickstart.md

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (1)** → **Foundational (2)** → user stories.
- **US1 (3)** depends only on Foundational. It is the MVP.
- **US2 (4)** depends on Foundational; manual validation needs SD1.5 from US1 (T050–T061).
- **US3 (5)** depends on Foundational (store interface T041); independent of US2.
- **US4 (6)** depends on Foundational; its manual scenario 3 uses US5 fixtures, its unit tests use stubs.
- **US5 (7)** depends on Foundational only — can be done before US1 to validate the core cheaply.
- **US6 (8)** depends on Foundational; T097 touches ModelList from US1.
- **Polish (9)** after desired stories.

### Shared files (sequence edits)

- `packages/genai/src/webnn/host.ts`: T042 → T065 → T074 → T077 → T080 → T081 → T084 → T093
- `apps/gen-ui/src/components/AddModel.tsx`: T066 → T078 → T085 → T094
- `apps/gen-ui/src/components/ModelList.tsx`: T068 → T082 → T097
- `packages/genai/src/webnn/image/registry.ts`: T040 → T061 → T090

### Parallel Opportunities

- Foundational: protocol (T008–T013), runtime (T018–T020), weights (T021, T022, T024, T026), `nn` (T033), schedulers (T037–T038), UI plumbing (T046–T048) are mutually independent.
- US1: components T054–T056, tokenizer T051–T053, schedulers T062–T064, UI components T066–T070.
- After Foundational: US3, US5, and US6 library work can proceed alongside US1.

---

## Parallel Example: User Story 1

```text
Task: "Implement text encoder component in .../sd15/text-encoder.ts"
Task: "Implement UNet component in .../sd15/unet.ts"
Task: "Implement VAE decoder component in .../sd15/vae.ts"
Task: "Implement CLIP BPE tokenizer in .../sd15/tokenizer.ts"
Task: "Implement DDIM scheduler in .../schedulers/ddim.ts"
```

---

## Implementation Strategy

### MVP First (User Story 1)

1. Phase 1 → Phase 2 (run unit + round-trip tests).
2. Optionally Phase 7 (fixture pipeline) to prove the host end-to-end on WebNN without a 2 GB model.
3. Phase 3 → validate quickstart scenarios 4–11, 20.

### Incremental Delivery

US1 → US2 (incomplete models, folders) → US3 (persistence) → US4/US5/US6 → Polish.

---

## Notes

- [P] = different files, no dependency on incomplete tasks.
- Commit after each task or logical group; stop at checkpoints to validate.
- gen-ui must import `@ahoge/genai/webnn` only in apps/gen-ui/src/host.ts (Constitution I).
