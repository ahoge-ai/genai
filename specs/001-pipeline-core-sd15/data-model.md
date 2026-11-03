# Data Model: Image Generation Host with SD1.5 txt2img

Entities, relationships, validation, and state. Wire types are defined in
[contracts/host-protocol.md](./contracts/host-protocol.md); browser-host internals in
[contracts/pipeline-api.md](./contracts/pipeline-api.md) and
[contracts/weights-api.md](./contracts/weights-api.md).

## Protocol entities (host-agnostic)

| Entity | Key fields | Rules |
|--------|-----------|-------|
| HostDescription | host id, initialized, source kinds, device summary, catalogs, pipelines | Static per session except device summary and `initialized` |
| ImageModelSource | `kind`: handle / path / url | Host accepts only its advertised kinds; only as `importModel`/`locateComponent` argument and in answers |
| App directory | name; layout `models/`, `downloads/models/<org>/<repo>/` | Required (read/write) before any method but `describe`/`initialize` |
| Import | id, picked file or folder (host-internal access) | Id host-generated; same file/folder ⇒ same id; picks inside the app directory become `app` locations; never scanned |
| FileLocation | `app` + path, or `import` + id + path | Relative, `/`-separated (`""` = root / the imported file); never contains handles |
| InputRequest / InputAnswer | id, kind (`permission`, `select-directory`, `confirm-download`, `select-files`, `choose`), details / answer or `declined` | Carried on streams; withdrawn when the stream is cancelled |
| DefaultSource | `hf`, repo `<org>/<repo>`, revision? | Declared by pipelines per component with the exact files needed |
| ImportResult | source location, pipeline, variant, component statuses, complete, compatibility, configuration? | `complete` ⇔ every component `located` and variant supported; `configuration` present iff complete |
| ComponentStatus | located / missing (+default sources) / mismatch (+reason) / conflict | See coverage rules |
| ComponentLocation | FileLocation + scheme/layout id | File or folder |
| ImageModelConfiguration | name, pipeline, variant, component (incl. file components) → location | Must be complete to add; stored as `models/<id>.json` with `version: 1` |
| ImageModelEntry | id, name, pipeline, configuration, availability (`available`/`needs-permission`/`missing-files`/`invalid`), actions, loaded | Id = configuration file stem |
| ActionDescriptor | name, task, label, input/output JSON Schema | Schema uses supported subset |
| LoadedImageModel | id, precision per component, current shape | Exists only while loaded |
| ImageGenerationRequest | modelId, action, input | Input validated against action schema |
| Events | progress / `warning` (non-terminal) / terminal (`done`, `loaded`, `output`) / error | Exactly one terminal or error per stream |
| HostError | code, message, details | Codes stable (host-protocol.md) |

## Browser host entities

| Entity | Key fields | Rules |
|--------|-----------|-------|
| Pipeline | id, components, shape constraint, required ops, predictionType, schedulers, diffusers class names, detect, actions | Scheduler ids must support predictionType |
| Component | id, inputs/outputs(env), weight manifest, naming schemes, default sources (+files), ops, shapeDependent, precision prefs | `w(name)` outside manifest throws at build |
| FileComponent | id, folder?, layouts of required files, default sources (+files), parse(files, layout) → value | Non-graph (e.g. tokenizer); parsed when located and at load; never bundled |
| NameScheme | id, folder, match, transform | Ordered; the one matching the most manifest tensors decides (earlier on ties) |
| SourceIndex | tensor entries (headers only), folder indexes | Built by readers; no bulk data read |
| TensorEntry | name, dtype, shape, offset, length, source | Offsets within source size |
| PrecisionPlan | per component: compute type, conversions | Resolved at load; shown in LoadEvents/LoadedImageModel |
| ShapeConstraint | width/height(/frames) ranges with multipleOf | Size schema fields generated from it |
| Scheduler | id, label, description, supports, create | Feeds `catalogs.scheduler` |
| Handle store (IndexedDB) | app directory handle; import id → file/folder handle | Only handles; never weights or configurations; imports no configuration references are dropped at `ready` and after `removeModel` |

## Coverage rules (FR-013, FR-014)

Per component: the naming scheme matching the most manifest tensors decides (earlier on ties) → all manifest tensors present with
compatible shape → `located`; otherwise `mismatch`. Matches from two different files →
`conflict`. Data types may differ from the manifest (resolved by precision). File components:
first layout with all files present (in the component's diffusers `folder`, or the root) and
parsing → `located`; parse failure or an incomplete layout → `mismatch`. Nothing in the imported
source → each default source whose exact files are present in `downloads/models/<org>/<repo>/`
(checked by path, never scanned) is tried the same way; first located wins → else `missing` with
the sources.

## Import flow

```text
importModel(source)
  → register import (same file/folder ⇒ same id; inside app directory ⇒ app location)
  → index metadata: file → reader by extension; folder → needs model_index.json; else no-reader
  → each pipeline's detect → 0: no-match | 1 | several: choose
  → coverage per component (own source, then app downloads by path)
  → per default source still needed: size lookup → confirm-download → write to
    downloads/models/<org>/<repo>/   (declined / no source → select-files → verify)
  → device compatibility
  → done { result }  (configuration when complete)
```

Replacing a component: `locateComponent({ pipelineId, componentId, source })` → status; the client
puts the located location into the configuration. Then `addModel(configuration)` re-runs index +
coverage on the configured locations and writes `models/<id>.json`.

## Host lifecycle

```text
 (start) ──initialize──▶ select-directory (first use) | permission (later) ──▶ ready
 any other method before ready → not-initialized
```

## Model entry lifecycle

```text
          addModel                 loadModel (events)
 (none) ──────────▶ available ─────────────────────▶ loaded ──generate──▶ loaded
                      │  ▲                             │
         permission   │  │ permission request          │ unloadModel
         lost/reload  ▼  │ (app or import)             ▼
               needs-permission                     available

 files moved/deleted → missing-files      unparseable file → invalid      removeModel → (none)
```

Load stages: `check` (ops + precision, no tensor data; event carries precision per component) → `read`/`convert`/`build` per component →
`loaded`. Generation stages: `validate` → `rebuild` (if size changed) → `encode` → `denoise`
(step i/n) → `decode` → `output`, with optional non-terminal `warning` events. Cancel during load → `available`; during generate → `loaded`.

## Task contract

`{ id, input: ZodObject, output: ZodObject }`; implementing actions use `restrict` (narrowing,
must be a subtype) and `extend` (new keys only). Exported to JSON Schema for ActionDescriptor.
