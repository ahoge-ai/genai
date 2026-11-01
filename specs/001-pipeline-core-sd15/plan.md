# Implementation Plan: Image Generation Host with SD1.5 txt2img

**Branch**: `001-pipeline-core-sd15` | **Date**: 2026-11-01 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/001-pipeline-core-sd15/spec.md`

## Summary

Define a serializable `ImageGenerationHost` protocol (describe, discover, download, add/list/
remove models, load/unload, generate) and build the **browser host**: model-first discovery from
files/folders on disk (File System Access API) via modality-tagged readers and per-pipeline
detection; persisted model entries (handles, never weights); loading with capability checks,
precision resolution, and per-tensor streaming into WebNN graphs defined in code; zod-authored
actions exposed as JSON Schema; interchangeable schedulers; config-derived sizes. Ship SD1.5
txt2img and a fixture pipeline, and a gen-ui that talks only to the host interface. Decisions are
in [research.md](./research.md).

## Technical Context

**Language/Version**: TypeScript 7 (strict), ES2022, ESM

**Primary Dependencies**: WebNN (local `webnn.d.ts`), File System Access API, IndexedDB, zod v4
(`.meta()`, `z.toJSONSchema`); UI: React 19, Mantine 9, React Flow 12, Vite 8

**Storage**: IndexedDB for model entries and file handles only; model files on user's disk

**Testing**: Vitest (Node unit + protocol round-trip tests); Vitest browser mode with Playwright
Chromium + WebNN for graph tests; manual end-to-end per [quickstart.md](./quickstart.md)

**Target Platform**: Desktop Chromium-based browsers with WebNN and File System Access API

**Project Type**: Library (`packages/genai`: protocol + browser host) + reference web app

**Performance Goals**: 25-step 512×512 image in under 60 s on a mid-range GPU (informational);
discovery of a single-file checkpoint in under 2 s (headers only)

**Constraints**: Interface fully serializable except host-advertised source kinds; WebNN-only
compute; no network during load/generate; no weights in browser storage; static shapes (rebuild
on size change); precision resolved per device; one tensor in JS memory at a time during load

**Scale/Scope**: One host, two pipelines (SD1.5, fixture), one task (txt2img), readers for
`.safetensors` and diffusers folders, four schedulers

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design.* Constitution v2.0.1.

| Principle | Status | How the design complies |
|-----------|--------|-------------------------|
| I. Host interface as the boundary | ✅ | gen-ui imports only `@ahoge/genai/protocol` types and a host instance; browser host computes via WebNN only; tokenizer/schedulers/pre/post in TS. |
| II. Graphs in code, weights mapped separately | ✅ | Components build graphs with `MLGraphBuilder`; naming schemes separate from topology (R5); manifests per component. |
| III. Schemas are the contract | ✅ | Actions authored in zod with `.meta()`; exposed as JSON Schema on model entries; UI renders JSON Schema only; txt2img task contract with enforced extension rules. |
| IV. Modality separation | ✅ | `ImageGenerationHost` and image readers are image-tagged; text branch not created (VI). |
| V. Model-agnostic core | ✅ | Detection, naming schemes, download sources, shape constraints, precision preferences are declared by pipelines; core resolves them generically. |
| VI. Simplicity | ✅ | Two readers, four schedulers (user-requested), main thread, single-size graph, no transport implementation (round-trip tests only). |
| VII. Serializable protocol | ✅ | All protocol types are JSON-serializable except `ImageModelSource` of kind `handle`; binary as `Uint8Array` with base64 rule; load/download/generate stream events and are cancellable. `discover` is not long-running (metadata only, no network, target under 2 s) so it returns a Promise, but it accepts a cancel signal. |
| Platform: model files on disk | ✅ | Handles persisted in IndexedDB; downloads written to user-chosen folder (R6, R17). |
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
│       ├── store.ts               # IndexedDB model entries + handles
│       ├── download.ts            # fetch → FileSystemWritableFileStream
│       ├── core/                  # modality-neutral internals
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
│               │                  #   (+ bundled vocab/merges), mapping, sources, index
│               └── test-pattern/  # fixture pipeline + tiny fixture model file
└── tests/
    ├── unit/                      # Node: readers, detection, coverage, precision, schedulers,
    │                              #   tokenizer, task rules, protocol round-trips
    └── browser/                   # WebNN: nn helpers, fixture pipeline end-to-end

apps/gen-ui/src/
├── App.tsx
├── host.ts                        # creates BrowserImageHost; rest of UI sees the interface
├── components/
│   ├── ModelList.tsx              # entries, availability, load/unload/remove, re-grant access
│   ├── AddModel.tsx               # pick file/folder → discover → choose match → complete → add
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
