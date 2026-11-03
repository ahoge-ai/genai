# Contract: Browser Host Weights API

Readers, naming schemes, coverage, precision, and loading inside the browser host
(`@ahoge/genai/webnn` core). Modality-neutral except where readers are tagged.

## Byte sources

```ts
interface ByteSource {
  name: string;                      // display name / relative path
  size: number;
  read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
}
function fileSource(handle: FileSystemFileHandle, name?: string): Promise<ByteSource>;  // File.slice
```

## Readers

```ts
interface TensorEntry {
  name: string;
  dataType: MLOperandDataType | "bfloat16";
  shape: number[];
  offset: number;                    // absolute byte offset within source
  length: number;
  source: ByteSource;
  location: FileLocation;            // protocol type: the file holding the tensor
  group?: string;                    // subfolder group (e.g. "unet") that folder naming schemes see
}

interface FileReader {
  kind: "file";
  modality: "image";
  extensions: string[];              // [".safetensors"]
  open(source: ByteSource, location: FileLocation, signal?: AbortSignal): Promise<TensorEntry[]>;
}

interface FolderReader {
  kind: "folder";
  modality: "image";
  id: string;                        // "diffusers"
  recognises(dir: FileSystemDirectoryHandle): Promise<boolean>;   // e.g. has model_index.json
  open(dir: FileSystemDirectoryHandle, root: Root, signal?: AbortSignal): Promise<FolderIndex>;
}

interface FolderIndex {
  readerId: string;
  className?: string;                              // model_index.json _class_name
  groups: { path: string; config?: unknown; entries: TensorEntry[] }[];  // per subfolder
}

interface SourceIndex {
  location: FileLocation;            // protocol type: the imported file or folder, or a download
  entries: TensorEntry[];            // tensors (headers only)
  folders: FolderIndex[];
  files: string[];                   // relative paths of the files available (file components)
  readFile(path: string): Promise<Blob | undefined>;
  locate(path: string): FileLocation;
}

function registerReader(r: FileReader | FolderReader): void;
// One picked file or folder (spec FR-010): folder → first folder reader that recognises it, else
// no-reader; file → reader for its extension, else no-reader. Nothing else is examined.
function indexSource(root: Root, modality: "image", signal?: AbortSignal): Promise<SourceIndex>;
// One component's root: a picked source (locateComponent, select-files) or a configured location
// (addModel verification, loadModel). A file → its reader (other files are only listed, for file
// components); a folder → its direct model files (`*.fp16.*` preferred), entries tagged `group`.
function indexComponentRoot(root: Root, modality: "image",
                            options?: { group?: string; signal?: AbortSignal }): Promise<SourceIndex>;

// Host-internal: an import or the app directory, plus how to name locations under it.
interface Root { handle: FileSystemFileHandle | FileSystemDirectoryHandle; locate(path: string): FileLocation }
// Roots (roots.ts): register(handle) → FileLocation, rootFor(location) → Root | null,
// permission(location), forgetUnreferenced(ids); handles persist in IndexedDB.
```

Files use the reader for their extension. `.safetensors`: read 8-byte LE header length, parse JSON header, skip
`__metadata__`, absolute offset `8 + headerLen + data_offsets[0]`; `corrupt-file` on bad length,
invalid JSON, or offsets past `size`. Diffusers: read `model_index.json`, then each subfolder's
`config.json` and `.safetensors` headers. If a subfolder has both full and `*.fp16.safetensors`
files, the fp16 file is indexed (smaller reads; precision is still resolved per device).

## Naming schemes

```ts
interface NameScheme {
  id: string;                                         // "ldm-single-file", "diffusers"
  folder?: string;                                    // diffusers subfolder, e.g. "unet"
  match(tensorName: string): string | null;           // → canonical name
  transform?(canonical: string, entry: TensorEntry): { shape: number[] };
}
```

## Coverage (used by importModel, locateComponent, and addModel verification)

```ts
function resolveCoverage(component: Component | FileComponent, index: SourceIndex,
                         options?: { downloads?: Downloads; scheme?: string; folder?: string })
  : Promise<{ status: ComponentStatus; tensors?; scheme?; value? }>;
// scheme: verify only the configured naming scheme / layout; folder: where file-component layouts are
// (default: the component's folder in diffusers folders, else the root).

// Host-internal view of downloads/models/: checked by path, never scanned.
interface Downloads {
  has(source: DefaultSource, files: string[]): Promise<boolean>;            // all files present
  index(source: DefaultSource, files: string[]): Promise<SourceIndex>;      // headers of those files
}
// Downloads.index builds the SourceIndex directly from the listed files: `.safetensors` headers via
// the file reader, grouped into one FolderIndex group per subfolder (`unet/…` → path "unet",
// with that subfolder's `config.json`), `files` = the listed paths. It does not use the diffusers
// folder reader, because `model_index.json` is never downloaded.
```

For each scheme: collect entries the scheme matches (restricted to its `folder` for folder
sources). The scheme with the most matched manifest names decides (the earlier one on ties; R5): all manifest names present with compatible
shape (after `transform`) → `located` (location: the file, or for folder schemes the folder holding
it, e.g. `…/unet`); else `mismatch`. Matches from two different files →
`conflict`. File components: in the component's `folder` (diffusers) or the root, the first layout
whose files are all present → read and `parse` → `located` (parse failure → `mismatch` with
`reason`); some files of a layout but no complete layout → `mismatch`. If nothing in the source
matches, each of the component's `sources` whose `files` are all present in
`downloads/models/<org>/<repo>/` is checked the same way (`Downloads.index`); first located wins.
Otherwise → `missing` with the component's `sources`. `locateComponent` runs the same rules on one
picked source for one component.

## Precision

```ts
function resolvePrecision(
  component: Component,
  entries: TensorEntry[],                             // component's located tensors
  opDataTypes: Record<string, MLOperandDataType[]>,   // from opSupportLimits()
  override?: MLOperandDataType,
): { computeType: MLOperandDataType; conversions: { from: string; to: string; tensors: number }[] };
// throws no-precision

function convert(data: Uint8Array, from: string, to: MLOperandDataType): ArrayBufferView;
// f16↔f32, bf16→f32, bf16→f16; f32→f16 clamps to ±65504 and counts overflows
```

Order: override → `precision.prefer` → entries' own dtype → smallest; filtered by ops support and
`precision.require`; first reachable by a known conversion.

## Loading

Per component, sequentially: `MLGraphBuilder` → for each manifest name: read tensor bytes from
its `ByteSource`, apply scheme transform, `convert` to compute type, `builder.constant` → `build`
→ `builder.build`. Emits `LoadEvent` progress in bytes per component. At most one tensor's data
held in JS at a time. Shape-dependent components are built at the default shape during load and
rebuilt by `ensureShape` when a request uses another size.
