# Feature Specification: Image Generation Host with SD1.5 txt2img

**Feature Branch**: `001-pipeline-core-sd15`

**Created**: 2026-11-01

**Status**: Draft (revised 2026-11-01: model-first discovery and host interface; revised
2026-11-02: app directory, default sources, input requests; models imported by picking a file or
folder, referenced in place)

**Input**: User description: "Pipeline core abstractions with Stable Diffusion 1.5 txt2img as the first vertical slice [...]" — revised in conversation: models are loaded model-first (point at a file or folder → identify pipeline and components), all generation goes through a serializable image generation host interface so it can later run over JSON-RPC against other hosts (e.g. Node/PyTorch); the host built now is a browser host using WebNN with model files on the user's disk via the File System Access API. Schedulers are selectable, valid sizes derive from model config, and precision is resolved from hardware support. Revised again: the host requires an app directory (like Electron's userData) holding model configurations and downloads; the user imports a model by picking one file or folder, which stays where it is; pipelines declare default sources (Hugging Face repos) for components, which are downloaded into the app directory after confirmation; hosts ask clients for input (permissions, confirmations, files, choices) through input requests.

## User Scenarios & Testing *(mandatory)*

Users: **end users** generating images through the reference UI, **client developers** driving a
host through its interface, and **pipeline authors** adding model runtimes to the browser host.

### User Story 1 - Import, add, and generate with an SD1.5 model (Priority: P1)

On first use, an end user chooses an app directory, where the app keeps model configurations and
downloads. They import an SD1.5 checkpoint by picking the file. The host identifies it as Stable
Diffusion 1.5 and locates its text encoder, denoising network, and image decoder in the file. The
checkpoint does not contain the tokenizer, so the host asks to download it from its default source
into the app directory; the user confirms. The user adds the model, loads it, picks the txt2img
action, fills in the form generated from the action's schema, and receives an image computed
entirely on their device.

**Why this priority**: The end-to-end proof of the whole stack: app directory, import,
default-source downloads, the host interface, loading, schema-driven settings, and on-device
generation.

**Independent Test**: With a supported browser, an empty app directory, and a complete SD1.5
single-file checkpoint on disk, run the flow in the UI and confirm a coherent image matching the
prompt, with network traffic only for the confirmed tokenizer download.

**Acceptance Scenarios**:

1. **Given** no app directory has been chosen, **When** the UI starts, **Then** the user is asked
   to choose one, nothing else is available until it is granted with read/write access, and once
   granted it contains `models/` and `downloads/models/`.
2. **Given** an app directory, **When** the user imports an SD1.5 single-file checkpoint, **Then**
   it is identified as Stable Diffusion 1.5 with text encoder, denoising network, and image decoder
   located in the file, and the tokenizer located in the app's downloads or missing with its
   default source. The file is not copied.
3. **Given** an import whose only missing component has a default source, **When** the host asks to
   download it, **Then** the request lists the files and total size; once confirmed the files are
   written to `downloads/models/<org>/<repo>/` with progress, the component is located, and the
   import finishes complete with a configuration ready to add.
4. **Given** a complete import, **When** the user names and adds it, **Then** a configuration file is
   written to the app directory's `models/` and the model appears in the model list with its
   available actions.
5. **Given** an added model, **When** the user loads it, **Then** load progress is shown, including
   the precision chosen for each component, and the model becomes ready.
6. **Given** a loaded model, **When** the user opens txt2img, **Then** the form shows the fields from
   the action's schema (prompt, negative prompt, size, scheduler, steps, guidance, seed) with
   defaults, limits, and labels; the scheduler field is a dropdown of compatible schedulers with
   their labels and descriptions.
7. **Given** a filled form, **When** the user generates, **Then** progress events are shown and the
   resulting image is displayed and can be saved.
8. **Given** identical model, inputs, scheduler, and seed, **When** generating twice on the same
   device, **Then** the images are identical.
9. **Given** a ready model, **When** the user changes scheduler or picks another supported size,
   **Then** generation proceeds without reloading the model or re-selecting files (a size change
   shows a rebuild stage).
10. **Given** an invalid form value, **When** the user tries to generate, **Then** a validation
    message is shown and no generation starts.
11. **Given** a fine-tuned SD1.5-architecture checkpoint, **When** the user imports it, **Then** it is
    identified as SD1.5, reuses the already-downloaded tokenizer without asking, and generates
    (visibly different) images.

---

### User Story 2 - Complete or adjust an imported model (Priority: P2)

The user imports a file with only some components (e.g. just the denoising network), or a
diffusers-layout folder, or wants a different image decoder (VAE) than the one in the checkpoint.
The host fills missing components from default sources after confirmation, or from files the user
picks; the user can replace a located component with a file they pick. Later imports needing the
same downloaded components find them without downloading again.

**Why this priority**: Partial files, diffusers folders, and separate VAE files are common, and
model files never live inside the browser, so completing a model by downloading to the app
directory or pointing at files on disk is a core path.

**Independent Test**: Import a UNet-only file, confirm the downloads, add, load, and generate; then
import a second UNet-only file and confirm it is complete without downloading. Import a diffusers
folder. Replace a model's VAE with a standalone VAE file.

**Acceptance Scenarios**:

1. **Given** a UNet-only file, **When** imported, **Then** it is identified as SD1.5 with text
   encoder and image decoder (and tokenizer, if not yet downloaded) missing, each with its default
   source, and the host asks to download them.
2. **Given** that request, **When** the user confirms, **Then** the files are written under
   `downloads/models/<org>/<repo>/` with progress and the components become located.
3. **Given** a missing component, **When** the user declines its download or it has no default
   source, **Then** the host asks the user to pick its file or folder; a match is located, a
   non-match is reported as a mismatch, and declining again leaves the component missing.
4. **Given** an incomplete import, **When** the user tries to add it, **Then** adding is refused with
   the list of missing components.
5. **Given** components already downloaded for one model, **When** another model needing them is
   imported, **Then** they are located from the app directory without a download.
6. **Given** a diffusers-layout SD1.5 folder, **When** imported, **Then** it is identified from its
   index and component configurations, and every component present in the folder, including the
   tokenizer, is located there.
7. **Given** an import or configuration, **When** the user picks a standalone VAE file to replace the
   image decoder, **Then** the file is checked against the component and, if it matches, used in
   the configuration; a file that does not match is reported as a mismatch.

---

### User Story 3 - Models persist across sessions (Priority: P2)

Model configurations live as files in the app directory and remain listed after reloading the
page; access to the app directory and imported files is remembered and only needs re-granting.

**Why this priority**: Re-importing every session would make the model list pointless.

**Independent Test**: Add a model, reload the page, re-grant access, load the model from the list,
and generate.

**Acceptance Scenarios**:

1. **Given** an added model, **When** the page is reloaded and the user re-grants access to the app
   directory, **Then** the model is listed.
2. **Given** a listed model whose imported files need access re-granted, **When** the user loads it,
   **Then** they are asked to grant access and loading continues once granted.
3. **Given** a listed model whose files were moved or deleted, **When** the user loads it, **Then**
   the model is shown as unavailable with the missing files named; the user can remove it.
4. **Given** an imported file or folder, **When** the user imports the same file or folder again
   (e.g. after access was lost), **Then** it keeps its import identifier and models referring to it
   stay valid.

---

### User Story 4 - Ambiguous or unrecognised models (Priority: P3)

When a file or folder matches more than one pipeline, the user chooses which; when it matches none,
they are told so.

**Independent Test**: Import a source matching two registered pipelines (fixture) and one matching
none.

**Acceptance Scenarios**:

1. **Given** a source matching several pipelines, **When** imported, **Then** the host asks the user
   to choose one before resolving components.
2. **Given** a source matching no pipeline, **When** imported, **Then** the import fails with the
   reason (no reader for the format, corrupt file, or no pipeline recognised the contents).
3. **Given** a recognised architecture variant the pipeline does not support (e.g. an inpainting
   denoising network), **When** imported, **Then** the result names the unsupported variant.

---

### User Story 5 - Add a pipeline without changing core or UI (Priority: P3)

A pipeline author adds a pipeline to the browser host (detection, components, default sources,
actions); models for it are imported and usable in the UI, including a model-specific form field,
with no core or UI changes.

**Independent Test**: Register a small fixture pipeline with an extra txt2img field and its own
detection; import a fixture model file, add, load, generate — with no edits to core or UI code.

**Acceptance Scenarios**:

1. **Given** the fixture pipeline, **When** its model file is imported, **Then** it is identified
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
   from the model's data types, **When** the model is imported or loaded, **Then** the unmet
   requirement is named and no tensor data is read.

### Edge Cases

- Truncated or corrupt file, a format with no reader, or a folder without `model_index.json` → the
  import fails with the reason; nothing is added.
- Two places both supply the same component → reported as a conflict.
- A component partially present (some tensors missing) → mismatch naming the missing tensors; never
  silently completed from a download. The user can replace it with a picked file.
- Download declined → nothing is written; the user is asked for files instead; declining that too
  leaves the component missing.
- Download interrupted or failed (including the source being unreachable) → no partial file is
  left; retrying the import restarts it.
- App directory access lost or not writable → the host asks to re-grant; a write that fails
  mid-download (e.g. disk full) → `write-failed`, and no partial file is left.
- An input request left unanswered when its stream is cancelled → the request is withdrawn.
- A configuration file in `models/` that cannot be parsed or names an unknown pipeline → listed as
  unavailable with the reason; never silently deleted.
- Removing a model → its configuration file is deleted, never model files; an import no longer
  referenced by any configuration is forgotten.
- Out of memory during load or generation → error surfaced; model returns to unloaded/ready; a
  lower-memory precision is suggested when one is supported.
- Cancel during import, download, load, or generation → stops promptly; state returns to before the
  call.
- Prompt longer than the model's text limit → truncated, and a non-terminal warning event tells
  the user.
- `generate` for a model that is not loaded → `not-loaded` error.
- Unloading a model with a generation in progress → the generation is cancelled first.

## Requirements *(mandatory)*

### Functional Requirements

**Host interface**

- **FR-001**: The library MUST define an image generation host interface with: initialize the
  host, answer input requests, import a model, locate a component, add/list/remove models, load a
  model, unload a model, generate. Clients MUST be able to use any host solely through this
  interface.
- **FR-002**: Every method's inputs, outputs, and events MUST be serializable for a JSON-RPC-style
  transport (binary payloads encodable by the transport). Host-specific values (e.g. browser file
  handles) MUST be confined to host-advertised source kinds and MUST NOT appear in model
  configurations or file locations.
- **FR-003**: A host MUST describe itself: whether it is initialized, accepted source kinds, device
  capability summary, and catalogs (e.g. schedulers with labels and descriptions).
- **FR-004**: Long-running operations (initialize, import, load, generate) MUST stream events and
  MUST be cancellable. Generation MAY emit non-terminal warnings.
- **FR-005**: Errors MUST carry a stable code and structured details so clients can render them.
- **FR-006**: The library MUST separate image and text generation; only the image host interface is
  delivered now.

**App directory, imports, and input requests**

- **FR-007**: The host MUST require an app directory before any method other than describing and
  initializing. Initializing MUST obtain read/write access to it (choosing it on first use,
  re-granting it in later sessions) and create `models/` and `downloads/models/` when absent.
- **FR-008**: File locations MUST be relative to a root: `{ type: "app", path }` (relative to the
  app directory) or `{ type: "import", id, path }` (relative to an imported file or folder).
  Imported files and folders stay where they are; each gets a host-generated import id, and
  importing the same file or folder again MUST keep that id (replacing the host's stored access).
  A pick inside the app directory MUST be stored as an app location. Host-internal access objects
  MUST never leave the host.
- **FR-009**: Hosts MUST ask clients for input through input requests carried on event streams:
  grant access (`permission`), choose a directory (`select-directory`), confirm a download
  (`confirm-download`), provide a component's files (`select-files`), choose among options
  (`choose`). Clients answer or decline through a response method; declining ends the request with
  a `declined` outcome the host handles or reports. Cancelling a stream withdraws its pending
  request.

**Importing**

- **FR-010**: Importing MUST take one file or one folder and examine nothing else. A folder is a
  diffusers-layout model if it contains `model_index.json` and is otherwise rejected; a file is
  read by the reader for its extension.
- **FR-011**: Importing MUST read only metadata (tensor headers, index and config files, and the
  small files of file components), never bulk tensor data.
- **FR-012**: Each pipeline MUST be able to recognise its models from metadata (single files: tensor
  names and shapes; diffusers folders: the index's pipeline class and component configurations),
  including variants. When more than one pipeline recognises a source the host MUST ask the user to
  choose; when none does the import MUST fail with the reason.
- **FR-013**: A component is located only if its weights are fully present with compatible shapes;
  partial presence is a mismatch and is never completed from elsewhere. File components (non-graph
  resources such as a tokenizer) MAY accept several layouts (e.g. `vocab.json` + `merges.txt`, or
  `tokenizer.json`) and are located only if all files of one layout are present and parse. Two
  places supplying the same component is a conflict.
- **FR-014**: Pipelines MUST be able to declare default sources for components, written as
  `{ type: "hf", repo: "<org>/<repo>" }` (optionally pinned to a revision), together with the exact
  repo files each component needs and how they are laid out. A component not found in the imported
  source MUST be located from the app directory's `downloads/models/<org>/<repo>/` when those files
  are present there.
- **FR-015**: For a missing component with a default source, the host MUST ask to download it with
  an input request listing the files and total size, and only after confirmation write them to
  `downloads/models/<org>/<repo>/<path in repo>`, reporting progress and never leaving a partial
  file visible. Downloaded files MUST be found by later imports needing them.
- **FR-016**: When a download is declined or a component has no default source, the host MUST ask
  the user for the component's file or folder and check it against the component.
- **FR-017**: An import MUST finish with the identified pipeline (and variant), the status of every
  component — located (with its file location), missing (with its default sources), mismatch (with
  details), or conflict — device compatibility (required operations supported; reachable
  precisions), and, when complete, a model configuration ready to add.
- **FR-018**: Clients MUST be able to check a picked file or folder against one component of a
  pipeline and receive its status and location, so a located component (e.g. the VAE) can be
  replaced in a configuration. SD1.5 MUST accept standalone VAE files in both single-file and
  diffusers naming.

**Model list**

- **FR-019**: Adding a model MUST accept only a complete configuration (pipeline + location for
  every component, including file components) and MUST re-verify it; it writes the configuration
  as a JSON file in the app directory's `models/` and returns a model entry with a stable id, name,
  pipeline, and actions.
- **FR-020**: Each model entry MUST list its actions with their task, input schema, and output
  schema as JSON Schema including presentation hints.
- **FR-021**: Model configurations MUST persist as files in `models/`, referencing files only
  through file locations (FR-008). The browser host MUST persist its access to the app directory and
  imports across sessions and MUST NOT store model weights or configurations in browser storage.
- **FR-022**: Listing models MUST read `models/` and report each entry's availability (available,
  access must be re-granted, files missing, invalid configuration); entries MUST be removable.
  Re-granting access MUST happen through `permission` input requests, so clients never call
  host-specific APIs.

**Loading and generation**

- **FR-023**: Loading MUST check required operations and resolve precision before reading tensor
  data, report the chosen precision per component in that first check event, then load all
  components with per-component progress.
- **FR-024**: Precision MUST be resolved from device-supported data types per operation, the
  model's data types, and pipeline preferences or stated constraints, converting weights when
  needed; loading MAY take a user precision override. Loading fails on precision only when no
  supported precision is reachable.
- **FR-025**: Unloading MUST release all resources of a loaded model.
- **FR-026**: Generating MUST take a model id, action name, and input; validate the input against
  the action's input schema; stream progress events; and finish with an output conforming to the
  action's output schema or an error. A model that is not loaded MUST produce `not-loaded`.
- **FR-027**: All model computation in the browser host MUST run on-device through WebNN. Network
  access happens only during an import that needs a default source: looking up file sizes for the
  confirmation, and downloading after confirmation. Reading and identifying models, loading, and
  generation make no network requests. The host bundles no model data. Device allocation failures
  MUST surface as `out-of-memory`.

**Schemas and catalogs**

- **FR-028**: The library MUST provide a shared txt2img task contract: base input (prompt, negative
  prompt, width, height, steps, guidance scale, seed) and base output (image). Implementing actions
  MAY narrow base fields and add fields; incompatible redefinition MUST be rejected at definition
  time.
- **FR-029**: Schemas MUST carry presentation hints (label, description, control, step, grouping,
  order); a choice field MAY reference a host catalog so clients render a typed dropdown with
  labels and descriptions from that catalog.

**Browser host pipelines**

- **FR-030**: A browser-host pipeline MUST be composed of components (WebNN graphs defined in code,
  each declaring its weight manifest, inputs, outputs, and operations used), file components, and
  non-graph steps. A model offers its pipeline's actions.
- **FR-031**: Mapping from model file tensor names to component weights MUST be separate from graph
  definitions and support multiple naming conventions per component.
- **FR-032**: Pipelines MUST declare valid input shapes as constraints derived from model config;
  action schemas MUST be generated from these constraints. A shape change MUST rebuild only
  shape-dependent components, re-reading weights from the configured files without user action.
- **FR-033**: Schedulers MUST be interchangeable implementations behind a common interface, each
  declaring the model formulations it supports; pipelines declare compatible schedulers and a
  default; actions expose the choice as a catalog-backed field limited to compatible schedulers.
- **FR-034**: Core abstractions MUST contain no logic specific to any single model family.

**SD1.5**

- **FR-035**: The browser host MUST include a Stable Diffusion 1.5 pipeline implementing txt2img:
  text encoder, denoising network, and image decoder components; a tokenizer file component
  accepting `vocab.json` + `merges.txt` or `tokenizer.json`; at least three compatible schedulers;
  sizes from its config (sides multiples of 64 within a declared range, default 512×512); identical
  inputs producing identical output on the same device.
- **FR-036**: SD1.5 MUST be importable from single-file checkpoints (common fine-tune format) and
  from diffusers-layout folders. Default sources: text encoder, denoising network, and image
  decoder from `stable-diffusion-v1-5/stable-diffusion-v1-5`; tokenizer from
  `openai/clip-vit-large-patch14`.

**Reference UI**

- **FR-037**: The UI MUST use only the host interface. It MUST provide: app directory setup and
  re-grant; importing a file or folder; rendering every input request kind (grant, choose
  directory, confirm download with files and size, provide files, choose); import progress and
  cancel; the import result with component status (components as nodes) and replacing a component
  with a picked file; naming and adding; the model list with availability; load/unload with
  progress; action selection; a form rendered solely from the action's JSON Schema and hints;
  generation progress, cancel, output display, and save.

### Key Entities

- **Image generation host**: Implementation of the host interface (browser/WebNN now; others later).
- **App directory**: Read/write folder the host requires; holds `models/` (configurations) and
  `downloads/models/<org>/<repo>/` (downloaded default-source files).
- **Import**: A file or folder the user picked, referenced in place, with a host-generated id.
- **File location**: A path relative to the app directory or an import.
- **Default source**: A pipeline-declared place to download a component (`hf` repo + files).
- **Input request**: A host's question to the client (grant, choose directory, confirm download,
  provide files, choose) and the client's answer.
- **Import result**: Pipeline (+variant) for a source, per-component status, device compatibility,
  and a configuration when complete.
- **Model configuration**: Complete pipeline + component locations; stored as a file in `models/`.
- **Model entry**: An added configuration with id, availability, and action descriptors.
- **Loaded model**: A model in memory with its resolved precision and current shape.
- **Action descriptor**: Action name, task, input/output JSON Schema.
- **Generation request / event**: Model id + action + input; progress, output, or error events.
- **Pipeline** (browser host): Detection, components, file components, steps, default sources,
  shape constraint, required operations, compatible schedulers, actions.
- **Component / weight manifest / naming convention**: As in the browser host's internals.
- **Scheduler / catalog**: Interchangeable sampler; host-provided list of labelled entries.
- **Task contract**: Shared base schemas (txt2img) that actions extend.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A first-time user goes from choosing an app directory and importing a complete
  checkpoint to a displayed image in under 5 minutes (excluding download time).
- **SC-002**: Base SD1.5 512×512 images are recognisably faithful to the prompt for at least 8 of 10
  standard test prompts, comparable to a reference implementation.
- **SC-003**: Fixed model, inputs, scheduler, and seed yield identical images 100% of the time on the
  same device.
- **SC-004**: At least two different SD1.5-compatible checkpoints are imported and generate with no
  library changes.
- **SC-005**: A UNet-only file becomes a usable model by confirming default-source downloads, and a
  second UNet-only file is then imported complete with no further download.
- **SC-006**: A fixture pipeline is imported, added, and generates with zero core or UI changes.
- **SC-007**: Network inspection shows requests only during imports that need default sources, and
  zero while importing a model whose components are all present, loading, and generating.
- **SC-008**: Every host method round-trips through JSON serialization (with binary encoding) in an
  automated test, demonstrating transport readiness.
- **SC-009**: At least three SD1.5 schedulers each produce a coherent image without reloading.
- **SC-010**: The same checkpoint loads and generates on devices with and without half-precision
  support (memory permitting).
- **SC-011**: At least three supported sizes generate in one session without re-selecting files.
- **SC-012**: After a page reload, re-granting access makes added models listed and usable.
- **SC-013**: 100% of unsupported-device cases tested report the unmet requirement before any tensor
  data is read.
- **SC-014**: Every configuration file in `models/` is plain JSON referencing files only by
  app-relative or import-relative locations.

## Assumptions

- Desktop Chromium-based browsers with WebNN and the File System Access API; mobile is out of scope.
- Only the browser host is built; Node/remote hosts and the JSON-RPC transport itself are out of
  scope (transport readiness is verified by serialization tests). A Node host would use a real
  path for its app directory, like Electron's `userData`, and real paths for imports.
- Only the image branch; text generation is out of scope.
- Readers delivered: `.safetensors` files and diffusers-layout folders; others (e.g. `.ckpt`, GGUF)
  can be added later.
- Imports are referenced in place, never copied; folders are never scanned for other models.
- Weights are never cached in browser storage; each load reads from the files on disk.
- The host bundles no model data; the CLIP tokenizer files come from their default source like any
  other component.
- Default sources are public Hugging Face repos downloadable without an access token; gated repos
  and tokens are out of scope. One revision per repo is kept in the downloads folder.
- The Hugging Face cache (`~/.cache/huggingface`) is not used; downloads go to the app directory as
  plain files in repo layout.
- SD1.5 variants other than the base txt2img architecture (inpainting, v-prediction) are recognised
  but unsupported.
- Only txt2img is delivered. Other operations become further actions of a pipeline: img2img and
  mask-blended inpainting work with any standard SD1.5 model (they add the VAE encoder, read from
  the same files), while dedicated inpainting models are a variant (9-channel denoising network).
  Actions will declare the components and variants they need when the first such action is added.
- SD1.5 sizes follow from its config (8× VAE downscale, three 2× UNet downsamples → multiples of 64);
  the upper bound is a practical memory/quality limit.
- Scheduler noise-schedule variants (e.g. Karras sigmas) are out of scope.
- Krea 2, Moss, LTX inform design review only (Constitution V, VI).
- The reference UI is a development/demo surface.
