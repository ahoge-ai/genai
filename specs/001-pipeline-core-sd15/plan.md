# Implementation Plan: Image Generation Host with SD1.5 txt2img

**Branch**: `001-pipeline-core-sd15` | **Date**: 2026-11-02 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/001-pipeline-core-sd15/spec.md`

## Summary

Define a serializable `ImageGenerationHost` protocol (describe, initialize, respond to input
requests, import a model, locate a component, add/list/remove models, load/unload, generate) and
build the **browser host**: a required read/write app directory (like Electron's `userData`)
holding model configurations (`models/`) and downloads (`downloads/models/<org>/<repo>/`);
model-first import of one picked file or folder (File System Access API), referenced in place,
via modality-tagged readers and per-pipeline detection; pipeline-declared default sources (Hugging
Face repos) downloaded into the app directory after confirmation; input requests for permissions,
confirmations, files, and choices; loading with capability checks,
precision resolution, and per-tensor streaming into WebNN graphs defined in code; zod-authored
actions exposed as JSON Schema; interchangeable schedulers; config-derived sizes. Ship SD1.5
txt2img and a fixture pipeline, and a gen-ui that talks only to the host interface. Decisions are
in [research.md](./research.md).

## Technical Context

**Language/Version**: TypeScript 7 (strict), ES2022, ESM

**Primary Dependencies**: WebNN (local `webnn.d.ts`), File System Access API, IndexedDB,
`@huggingface/hub` (downloads; plain `fetch` fallback, R6), zod v4
(`.meta()`, `z.toJSONSchema`); UI: React 19, Mantine 9, React Flow 12, Vite 8

**Storage**: App directory on the user's disk: `models/*.json` configurations and
`downloads/models/<org>/<repo>/` files; IndexedDB holds only the app directory and import handles;
model files on disk, referenced in place

**Testing**: Vitest (Node unit + protocol round-trip tests); Vitest browser mode with Playwright
Chromium + WebNN for graph tests; manual end-to-end per [quickstart.md](./quickstart.md)

**Target Platform**: Desktop Chromium-based browsers with WebNN and File System Access API

**Project Type**: Library (`packages/genai`: protocol + browser host) + reference web app

**Performance Goals**: 25-step 512×512 image in under 60 s on a mid-range GPU (informational);
import of a complete single-file checkpoint in under 2 s (headers only)

**Constraints**: Interface fully serializable except host-advertised source kinds; WebNN-only
compute; network only while an import fetches default sources (size lookup + confirmed download; none
while reading models, loading, generating); no weights in browser storage; static shapes (rebuild
on size change); precision resolved per device; one tensor in JS memory at a time during load

**Scale/Scope**: One host, two pipelines (SD1.5, fixture), one task (txt2img), readers for
`.safetensors` and diffusers folders, four schedulers

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design.* Constitution v2.0.2.

| Principle | Status | How the design complies |
|-----------|--------|-------------------------|
| I. Host interface as the boundary | ✅ | Interface: initialize, respond, importModel, locateComponent, add/list/remove, load/unload, generate (host-protocol.md); gen-ui imports only `@ahoge/genai/protocol` types and a host instance; browser host computes via WebNN only; tokenizer/schedulers/pre/post in TS. |
| II. Graphs in code, weights mapped separately | ✅ | Components build graphs with `MLGraphBuilder`; naming schemes separate from topology (R5); manifests per component. |
| III. Schemas are the contract | ✅ | Actions authored in zod with `.meta()`; exposed as JSON Schema on model entries; UI renders JSON Schema only; txt2img task contract with enforced extension rules. |
| IV. Modality separation | ✅ | `ImageGenerationHost` and image readers are image-tagged; text branch not created (VI). |
| V. Model-agnostic core | ✅ | Detection, naming schemes, download sources, shape constraints, precision preferences are declared by pipelines; core resolves them generically. |
| VI. Simplicity | ✅ | Two readers, four schedulers (user-requested), main thread, single-size graph, no transport implementation (round-trip tests only). |
| VII. Serializable protocol | ✅ | All protocol types are JSON-serializable except `ImageModelSource` of kind `handle`; binary as `Uint8Array` with base64 rule; initialize/importModel/load/generate stream events, carry input requests (R18), and are cancellable; FileLocations replace handles in configurations. |
| Platform: model files on disk | ✅ | Imports referenced in place; downloads written to the user-chosen app directory; configurations are files in `models/` referencing `FileLocation`s, never handles; only the app directory and import handles are in IndexedDB, host-internal (R6, R17). |
| Platform: static shapes / capability checks / memory | ✅ | R9, R13; R2, R3; R4. |

**Post-design re-check**: [contracts/](./contracts/) separate the protocol from browser-host
internals; no violations. Complexity Tracking empty.

## Project Structure

### Documentation (this feature)

```text
specs/001-pipeline-core-sd15/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   ├── host-protocol.md     # ImageGenerationHost and all wire types
│   ├── pipeline-api.md      # browser host internals: pipelines, components, actions, schedulers
│   ├── weights-api.md       # readers, naming schemes, coverage, precision, loading
│   └── txt2img-task.md      # task contract, schema meta, JSON Schema exposure
└── tasks.md                 # /speckit-tasks output
```

### Source Code (repository root)

```text
packages/genai/
├── src/
│   ├── index.ts
│   ├── protocol/                  # @ahoge/genai/protocol — host-agnostic, serializable
│   │   ├── image-host.ts          # ImageGenerationHost + wire types
│   │   ├── errors.ts              # error codes
│   │   ├── schema-meta.ts         # FieldMeta/OutputMeta
│   │   └── tasks/txt2img.ts       # zod task contract (+ JSON Schema export helper)
│   └── webnn/                     # @ahoge/genai/webnn — browser host
│       ├── host.ts                # BrowserImageHost implements ImageGenerationHost
│       ├── errors.ts              # classify WebNN failures (out-of-memory, ...)
│       ├── roots.ts               # app directory + import handles (IndexedDB), FileLocation resolve
│       ├── models-dir.ts          # models/*.json configurations
│       ├── input.ts               # input request queue (respond, withdraw on cancel)
│       ├── download.ts            # HF source → downloads/models/<org>/<repo>/ via writable streams
│       ├── core/                  # modality-neutral internals
│       │   ├── component.ts       # Component, FileComponent, ComponentSource types
│       │   ├── webnn/             # webnn.d.ts, context, opSupportLimits
│       │   ├── nn/                # layer helpers
│       │   ├── weights/           # ByteSource, readers (safetensors, diffusers folder),
│       │   │                      #   naming schemes, coverage, precision, conversion, loader
│       │   └── runtime/           # progress events, cancellation, PRNG
│       └── image/
│           ├── pipeline.ts        # defineImagePipeline, detect, Component, Action
│           ├── registry.ts        # registered pipelines
│           ├── schedulers/        # euler, euler-ancestral, ddim, dpmpp-2m, catalog
│           └── pipelines/
│               ├── sd15/          # config, detect, text-encoder, unet, vae, tokenizer
│               │                  #   (file component), mapping, sources, index
│               └── test-pattern/  # fixture pipeline + tiny fixture model file
└── tests/
    ├── unit/                      # Node: readers, detection, coverage, precision, schedulers,
    │                              #   tokenizer, task rules, protocol round-trips
    └── browser/                   # WebNN: nn helpers, fixture pipeline end-to-end

apps/gen-ui/src/
├── App.tsx                        # gated on initialize(): app directory setup / re-grant
├── host.ts                        # creates BrowserImageHost; rest of UI sees the interface
├── components/
│   ├── InputRequest.tsx           # renders any input request; pickers + respond()
│   ├── ImportModel.tsx            # pick file/folder → importModel stream → result → replace → add
│   ├── ModelList.tsx              # entries, availability, load/unload/remove
│   ├── ComponentGraph.tsx         # React Flow nodes coloured by component status
│   ├── SchemaForm.tsx             # JSON Schema + hints → Mantine controls (catalog dropdowns)
│   ├── GenerateView.tsx           # action picker, progress, cancel
│   └── OutputView.tsx             # renders by output kind
└── hooks/useHostStream.ts         # consumes AsyncIterable events
```

**Structure Decision**: Keep the monorepo; `packages/genai` gets `protocol/` and `webnn/` subpath
exports (`@ahoge/genai/protocol`, `@ahoge/genai/webnn`), replacing the existing `./image` export
and moving the current `src/image/` stub into `webnn/image/`. Split into packages only when a
second host exists.

## Complexity Tracking

No constitution violations.
