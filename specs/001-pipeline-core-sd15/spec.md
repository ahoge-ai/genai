# Feature Specification: Image Generation Host with SD1.5 txt2img

**Feature Branch**: `001-pipeline-core-sd15`

**Created**: 2026-11-01

**Status**: Draft (revised 2026-11-01: model-first discovery and host interface)

**Input**: User description: "Pipeline core abstractions with Stable Diffusion 1.5 txt2img as the first vertical slice [...]" — revised in conversation: models are loaded model-first (point at a file or folder → discover pipeline and components), all generation goes through a serializable image generation host interface (discover, addModel, listModels, loadModel, unloadModel, generate) so it can later run over JSON-RPC against other hosts (e.g. Node/PyTorch); the host built now is a browser host using WebNN with model files on the user's disk via the File System Access API. Schedulers are selectable, valid sizes derive from model config, and precision is resolved from hardware support.

## User Scenarios & Testing *(mandatory)*

Users: **end users** generating images through the reference UI, **client developers** driving a
host through its interface, and **pipeline authors** adding model runtimes to the browser host.

### User Story 1 - Discover, add, and generate with an SD1.5 model (Priority: P1)

An end user points the UI at an SD1.5 checkpoint file on their disk. The host identifies it as
Stable Diffusion 1.5 and locates every component. The user adds it to their model list, loads it,
picks the txt2img action, fills in the form generated from the action's schema, and receives an
image computed entirely on their device.

**Why this priority**: The end-to-end proof of the whole stack: discovery, the host interface,
loading, schema-driven settings, and on-device generation.

**Independent Test**: With a supported browser and a complete SD1.5 single-file checkpoint, run the
flow in the UI and confirm a coherent image matching the prompt, with no network traffic during
load or generation.

**Acceptance Scenarios**:

1. **Given** a complete SD1.5 checkpoint file, **When** the user selects it, **Then** discovery
   returns one model identified as Stable Diffusion 1.5 with all components located.
2. **Given** a discovered complete model, **When** the user adds it, **Then** it appears in the
   model list with its available actions.
3. **Given** an added model, **When** the user loads it, **Then** load progress is shown, including
   the precision chosen for each component, and the model becomes ready.
4. **Given** a loaded model, **When** the user opens txt2img, **Then** the form shows the fields from
   the action's schema (prompt, negative prompt, size, scheduler, steps, guidance, seed) with
   defaults, limits, and labels; the scheduler field is a dropdown of compatible schedulers with
   their labels and descriptions.
5. **Given** a filled form, **When** the user generates, **Then** progress events are shown and the
   resulting image is displayed and can be saved.
6. **Given** identical model, inputs, scheduler, and seed, **When** generating twice on the same
   device, **Then** the images are identical.
7. **Given** a ready model, **When** the user changes scheduler or picks another supported size,
   **Then** generation proceeds without reloading the model or re-selecting files (a size change
   shows a rebuild stage).
8. **Given** an invalid form value, **When** the user tries to generate, **Then** a validation
   message is shown and no generation starts.
9. **Given** a fine-tuned SD1.5-architecture checkpoint, **When** the user runs the same flow,
   **Then** it is discovered as SD1.5 and generates (visibly different) images.

---

### User Story 2 - Complete an incomplete model (Priority: P2)

An end user points at a file that contains only some components (e.g. just the denoising network).
Discovery identifies the pipeline and reports which components are missing, each with known
download sources and sizes. The user either points at existing files on disk for those components
or downloads them to a folder they choose, then adds the completed model.

**Why this priority**: Partial files are common, and model files never live inside the browser, so
completing a model by locating or downloading files to disk is a core path.

**Independent Test**: Discover a UNet-only file, download the missing components to a chosen folder
(or point at existing ones), add, load, and generate.

**Acceptance Scenarios**:

1. **Given** a UNet-only file, **When** discovered, **Then** the result is SD1.5, marked incomplete,
   with text encoder and VAE listed as missing, each with a download source and size.
2. **Given** an incomplete discovery, **When** the user chooses a folder and confirms download,
   **Then** the files are written to that folder with progress shown and the components become
   located.
3. **Given** an incomplete discovery, **When** the user instead points at existing files, **Then**
   those are checked against the missing components and located if they match.
4. **Given** an incomplete model, **When** the user tries to add it, **Then** adding is refused with
   the list of missing components.
5. **Given** a folder previously populated by a download (or any diffusers-layout model folder),
   **When** the user points discovery at that folder, **Then** it is discovered as a complete model.

---

### User Story 3 - Model list persists across sessions (Priority: P2)

Added models remain in the user's model list after reloading the page; model files stay where they
are on disk.

**Why this priority**: Re-discovering every session would make the model list pointless.

**Independent Test**: Add a model, reload the page, load the model from the list, and generate.

**Acceptance Scenarios**:

1. **Given** an added model, **When** the page is reloaded, **Then** the model is listed.
2. **Given** a listed model whose file access must be re-granted, **When** the user loads it,
   **Then** they are prompted to grant access and loading continues once granted.
3. **Given** a listed model whose files were moved or deleted, **When** the user loads it, **Then**
   the model is shown as unavailable with the missing files named; the user can remove it.

---

### User Story 4 - Ambiguous or unrecognised models (Priority: P3)

When a file or folder matches more than one pipeline, the user chooses which; when it matches none,
they are told so.

**Independent Test**: Discover a source matching two registered pipelines (fixture) and one matching
none.

**Acceptance Scenarios**:

1. **Given** a source matching several pipelines, **When** discovered, **Then** all matches are
   returned and the UI asks the user to choose before adding.
2. **Given** a source matching no pipeline, **When** discovered, **Then** an empty result is shown
   with the reason (no reader for the format, or no pipeline recognised the contents).
3. **Given** a recognised architecture variant the pipeline does not support (e.g. an inpainting
   denoising network), **When** discovered, **Then** the result names the unsupported variant.

---

### User Story 5 - Add a pipeline without changing core or UI (Priority: P3)

A pipeline author adds a pipeline to the browser host (detection, components, actions); models for
it are discovered and usable in the UI, including a model-specific form field, with no core or UI
changes.

**Independent Test**: Register a small fixture pipeline with an extra txt2img field and its own
detection; discover a fixture model file, add, load, generate — with no edits to core or UI code.

**Acceptance Scenarios**:

1. **Given** the fixture pipeline, **When** its model file is discovered, **Then** it is identified
   and its form shows base and extra fields.
2. **Given** a pipeline redefining a base txt2img field incompatibly, **When** it is defined, **Then**
   this is rejected at definition time.

---

### User Story 6 - Clear failure on unsupported hardware (Priority: P3)

Users whose browser or device cannot run a model are told before any tensor data is read.

**Acceptance Scenarios**:

1. **Given** a browser without WebNN, **When** the UI starts, **Then** the host reports it cannot
   generate and why.
2. **Given** a device missing an operation a pipeline needs, or supporting no precision reachable
   from the model's data types, **When** the model is discovered or loaded, **Then** the unmet
   requirement is named and no tensor data is read.

### Edge Cases

- Truncated or corrupt file, or a format with no reader → discovery reports it; nothing is added.
- Two provided sources both contain the same component → discovery reports the conflict.
- A component partially present (some tensors missing) → mismatch naming the missing tensors; never
  silently completed from a download.
- Download interrupted or failed → partial file is not treated as located; retry restarts it.
- Chosen download folder lacks write permission → `permission-required` before downloading. A write that fails
  mid-download (e.g. disk full) → `write-failed`, and no partial file is left.
- Out of memory during load or generation → error surfaced; model returns to unloaded/ready; a
  lower-memory precision is suggested when one is supported.
- Cancel during load, download, or generation → stops promptly; state returns to before the call.
- Prompt longer than the model's text limit → truncated, and a non-terminal warning event tells
  the user.
- `generate` for a model that is not loaded → `not-loaded` error.
- Unloading a model with a generation in progress → the generation is cancelled first.

## Requirements *(mandatory)*

### Functional Requirements

**Host interface**

- **FR-001**: The library MUST define an image generation host interface with: discover a source,
  add a model configuration, list models, load a model, unload a model, generate. Clients MUST be
  able to use any host solely through this interface.
- **FR-002**: Every method's inputs, outputs, and events MUST be serializable for a JSON-RPC-style
  transport (binary payloads encodable by the transport). Host-specific source values (e.g. browser
  file handles) MUST be confined to host-advertised source kinds.
- **FR-003**: A host MUST describe itself: accepted source kinds, device capability summary, and
  catalogs (e.g. schedulers with labels and descriptions).
- **FR-004**: Long-running operations (load, download, generate) MUST stream progress events and
  MUST be cancellable; discovery MUST be cancellable. Generation MAY emit non-terminal warnings.
- **FR-005**: Errors MUST carry a stable code and structured details so clients can render them.
- **FR-006**: The library MUST separate image and text generation; only the image host interface is
  delivered now.

**Discovery**

- **FR-007**: Discovering a source MUST return zero or more discovered models, each naming the
  identified pipeline (and variant, if any) and the status of every component: located (with its
  location), missing (with known download sources and sizes), or mismatched (with details).
- **FR-008**: If the source is a folder, folder readers MUST be tried; otherwise file readers
  selected by file extension. A folder not recognised by any folder reader MUST be treated as the
  set of model files it directly contains.
- **FR-009**: Discovery MUST read only metadata (headers, index files), never bulk tensor data,
  and MUST make no network requests (download sizes come from pipeline-declared sources).
- **FR-010**: Each pipeline MUST be able to recognise its models from metadata; when more than one
  pipeline recognises a source, all matches MUST be returned for the user to choose.
- **FR-011**: A component is located only if its weights are fully present with compatible shapes;
  partial presence is a mismatch. Two sources supplying the same component is a conflict.
- **FR-012**: Discovery MUST annotate each result with device compatibility (required operations
  supported; reachable precisions).
- **FR-013**: The host MUST be able to download a missing component's files from a listed source to
  a user-chosen location, writing them in a layout that discovery recognises, reporting progress,
  and returning their new locations. Downloads MUST start only on explicit user request.
- **FR-014**: The host MUST be able to check user-indicated existing files against a discovered
  model's missing components.

**Model list**

- **FR-015**: Adding a model MUST accept only a complete configuration (pipeline + location for
  every component) and MUST re-verify it; it returns a model entry with a stable id, name,
  pipeline, and actions.
- **FR-016**: Each model entry MUST list its actions with their task, input schema, and output
  schema as JSON Schema including presentation hints.
- **FR-017**: The browser host MUST persist model entries (configuration and file access handles)
  across sessions, and MUST NOT store model weights in browser storage.
- **FR-018**: Listing models MUST report each entry's availability (available, access must be
  re-granted, files missing); entries MUST be removable. Hosts that need users to re-grant file
  access MUST offer it as an optional, advertised interface method, so clients never call
  host-specific APIs.

**Loading and generation**

- **FR-019**: Loading MUST check required operations and resolve precision before reading tensor
  data, report the chosen precision per component in that first check event, then load all
  components with per-component progress.
- **FR-020**: Precision MUST be resolved from device-supported data types per operation, the
  model's data types, and pipeline preferences or stated constraints, converting weights when
  needed; loading MAY take a user precision override. Loading fails on precision only when no
  supported precision is reachable.
- **FR-021**: Unloading MUST release all resources of a loaded model.
- **FR-022**: Generating MUST take a model id, action name, and input; validate the input against
  the action's input schema; stream progress events; and finish with an output conforming to the
  action's output schema or an error. A model that is not loaded MUST produce `not-loaded`.
- **FR-023**: All model computation in the browser host MUST run on-device through WebNN; no
  network access occurs during load or generation (bundled host assets are fetched at host
  startup, not on load). Device allocation failures MUST surface as `out-of-memory`.

**Schemas and catalogs**

- **FR-024**: The library MUST provide a shared txt2img task contract: base input (prompt, negative
  prompt, width, height, steps, guidance scale, seed) and base output (image). Implementing actions
  MAY narrow base fields and add fields; incompatible redefinition MUST be rejected at definition
  time.
- **FR-025**: Schemas MUST carry presentation hints (label, description, control, step, grouping,
  order); a choice field MAY reference a host catalog so clients render a typed dropdown with
  labels and descriptions from that catalog.

**Browser host pipelines**

- **FR-026**: A browser-host pipeline MUST be composed of components (WebNN graphs defined in code,
  each declaring its weight manifest, inputs, outputs, and operations used) and non-graph steps.
- **FR-027**: Mapping from model file tensor names to component weights MUST be separate from graph
  definitions and support multiple naming conventions per component.
- **FR-028**: Pipelines MUST declare valid input shapes as constraints derived from model config;
  action schemas MUST be generated from these constraints. A shape change MUST rebuild only
  shape-dependent components, re-reading weights from the configured files without user action.
- **FR-029**: Schedulers MUST be interchangeable implementations behind a common interface, each
  declaring the model formulations it supports; pipelines declare compatible schedulers and a
  default; actions expose the choice as a catalog-backed field limited to compatible schedulers.
- **FR-030**: Core abstractions MUST contain no logic specific to any single model family.

**SD1.5**

- **FR-031**: The browser host MUST include a Stable Diffusion 1.5 pipeline implementing txt2img:
  text encoder, denoising network, and image decoder components; a bundled tokenizer; at least
  three compatible schedulers; sizes from its config (sides multiples of 64 within a declared range,
  default 512×512); identical inputs producing identical output on the same device.
- **FR-032**: SD1.5 MUST be discoverable from single-file checkpoints (common fine-tune format) and
  from diffusers-layout folders, and MUST list known download sources for each component.

**Reference UI**

- **FR-033**: The UI MUST use only the host interface. It MUST provide: choosing a file or folder
  to discover; choosing among multiple matches; showing component status (with components as
  nodes); completing missing components by download-to-folder or pointing at files; adding; the
  model list with availability; load/unload with progress; action selection; a form rendered solely
  from the action's JSON Schema and hints; generation progress, cancel, output display, and save.

### Key Entities

- **Image generation host**: Implementation of the host interface (browser/WebNN now; others later).
- **Model source**: What discovery is pointed at — a file or folder, in a host-advertised kind.
- **Discovered model**: Pipeline (+variant) match for a source, with per-component status and device
  compatibility.
- **Component location**: Where a component's weights are (source + naming convention).
- **Model configuration**: Complete pipeline + component locations, ready to add.
- **Model entry**: An added, persisted configuration with id, availability, and action descriptors.
- **Loaded model**: A model in memory with its resolved precision and current shape.
- **Action descriptor**: Action name, task, input/output JSON Schema.
- **Generation request / event**: Model id + action + input; progress, output, or error events.
- **Pipeline** (browser host): Detection, components, steps, shape constraint, required operations,
  compatible schedulers, actions.
- **Component / weight manifest / naming convention**: As in the browser host's internals.
- **Scheduler / catalog**: Interchangeable sampler; host-provided list of labelled entries.
- **Task contract**: Shared base schemas (txt2img) that actions extend.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A first-time user goes from choosing a complete checkpoint file to a displayed image in
  under 5 minutes.
- **SC-002**: Base SD1.5 512×512 images are recognisably faithful to the prompt for at least 8 of 10
  standard test prompts, comparable to a reference implementation.
- **SC-003**: Fixed model, inputs, scheduler, and seed yield identical images 100% of the time on the
  same device.
- **SC-004**: At least two different SD1.5-compatible checkpoints are discovered and generate with no
  library changes.
- **SC-005**: A UNet-only file becomes a usable model by downloading the missing components to a
  chosen folder, and that folder is later discoverable on its own as a complete model.
- **SC-006**: A fixture pipeline is discovered, added, and generates with zero core or UI changes.
- **SC-007**: Network inspection shows zero requests during loading and generation.
- **SC-008**: Every host method round-trips through JSON serialization (with binary encoding) in an
  automated test, demonstrating transport readiness.
- **SC-009**: At least three SD1.5 schedulers each produce a coherent image without reloading.
- **SC-010**: The same checkpoint loads and generates on devices with and without half-precision
  support (memory permitting).
- **SC-011**: At least three supported sizes generate in one session without re-selecting files.
- **SC-012**: An added model is listed and usable after a page reload.
- **SC-013**: 100% of unsupported-device cases tested report the unmet requirement before any tensor
  data is read.

## Assumptions

- Desktop Chromium-based browsers with WebNN and the File System Access API; mobile is out of scope.
- Only the browser host is built; Node/remote hosts and the JSON-RPC transport itself are out of
  scope (transport readiness is verified by serialization tests).
- Only the image branch; text generation is out of scope.
- Readers delivered: `.safetensors` files and diffusers-layout folders; others (e.g. `.ckpt`, GGUF)
  can be added later.
- Weights are never cached in browser storage; each load reads from the files on disk.
- The CLIP tokenizer files are bundled with the host (small, static), so they are never "missing".
- SD1.5 variants other than the base txt2img architecture (inpainting, v-prediction) are recognised
  but unsupported.
- SD1.5 sizes follow from its config (8× VAE downscale, three 2× UNet downsamples → multiples of 64);
  the upper bound is a practical memory/quality limit.
- Scheduler noise-schedule variants (e.g. Karras sigmas) are out of scope.
- Krea 2, Moss, LTX inform design review only (Constitution V, VI).
- The reference UI is a development/demo surface.
