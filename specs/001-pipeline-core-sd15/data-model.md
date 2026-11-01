# Data Model: Image Generation Host with SD1.5 txt2img

Entities, relationships, validation, and state. Wire types are defined in
[contracts/host-protocol.md](./contracts/host-protocol.md); browser-host internals in
[contracts/pipeline-api.md](./contracts/pipeline-api.md) and
[contracts/weights-api.md](./contracts/weights-api.md).

## Protocol entities (host-agnostic)

| Entity | Key fields | Rules |
|--------|-----------|-------|
| HostDescription | host id, source kinds, device summary, catalogs, capabilities (`authorize`), pipelines | Static per session except device summary |
| ImageModelSource | `kind`: handle / path / url | Host accepts only its advertised kinds |
| DiscoveredImageModel | pipeline, variant, component statuses, complete, compatibility | `complete` ⇔ every component `located` and variant supported |
| ComponentStatus | located / missing (+downloads) / mismatch / conflict | See coverage rules |
| DownloadOption | files (url, relative path, bytes), total | Paths form a discoverable layout |
| ImageModelConfiguration | name, pipelineId, variant, component → location | Must be complete to add |
| ImageModelEntry | id, name, pipeline, configuration, availability, actions, loaded | Persisted; id stable |
| ActionDescriptor | name, task, label, input/output JSON Schema | Schema uses supported subset |
| LoadedImageModel | id, precision per component, current shape | Exists only while loaded |
| ImageGenerationRequest | modelId, action, input | Input validated against action schema |
| Events | progress / `warning` (non-terminal) / terminal (`done`, `loaded`, `output`) / error | Exactly one terminal or error per stream |
| HostError | code, message, details | Codes stable (host-protocol.md) |

## Browser host entities

| Entity | Key fields | Rules |
|--------|-----------|-------|
| Pipeline | id, components, assets, shape constraint, required ops, predictionType, schedulers, diffusers class names, detect, actions | Scheduler ids must support predictionType |
| Component | id, inputs/outputs(env), weight manifest, naming schemes, downloads, ops, shapeDependent, precision prefs | `w(name)` outside manifest throws at build |
| NameScheme | id, folder, match, transform | Ordered; first with any match decides |
| SourceIndex | tensor entries (headers only), folder indexes | Built by readers; no bulk data read |
| TensorEntry | name, dtype, shape, offset, length, source | Offsets within source size |
| PrecisionPlan | per component: compute type, conversions | Resolved at load; shown in LoadEvents/LoadedImageModel |
| ShapeConstraint | width/height(/frames) ranges with multipleOf | Size schema fields generated from it |
| Scheduler | id, label, description, supports, create | Feeds `catalogs.scheduler` |
| Stored entry (IndexedDB) | entry + FileSystemHandles per location | Never contains weights |

## Coverage rules (FR-011)

Per component: first naming scheme matching ≥1 tensor decides → all manifest tensors present with
compatible shape → `located`; otherwise `mismatch`. Matches from two different sources →
`conflict`. No scheme matches → `missing` (with `downloads`). Data types may differ from the
manifest (resolved by precision).

## Discovery flow

```text
discover(sources)
  → indexSources (folder readers | file readers by extension; headers only)
  → for each pipeline: detect(index) → match?        (diffusers: also _class_name)
  → for each match: resolveCoverage per component, attach downloads, device compatibility
  → DiscoveredImageModel[]   (0 = no-match reason; >1 = user chooses)
```

Completing: `download(option, folder)` → locations; or `discover(original + extra files)`.
Then `addModel(configuration)` re-runs index + coverage on the configured locations.

## Model entry lifecycle

```text
          addModel                 loadModel (events)
 (none) ──────────▶ available ─────────────────────▶ loaded ──generate──▶ loaded
                      │  ▲                             │
         permission   │  │ authorize                   │ unloadModel
         lost/reload  ▼  │                             ▼
               needs-permission                     available

 files moved/deleted → missing-files      removeModel → (none)
```

Load stages: `check` (ops + precision, no tensor data; event carries precision per component) → `read`/`convert`/`build` per component →
`loaded`. Generation stages: `validate` → `rebuild` (if size changed) → `encode` → `denoise`
(step i/n) → `decode` → `output`, with optional non-terminal `warning` events. Cancel during load → `available`; during generate → `loaded`.

## Task contract

`{ id, input: ZodObject, output: ZodObject }`; implementing actions use `restrict` (narrowing,
must be a subtype) and `extend` (new keys only). Exported to JSON Schema for ActionDescriptor.
