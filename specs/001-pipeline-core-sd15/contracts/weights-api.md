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
  location: ComponentLocationRef;    // to build protocol ComponentLocation
}

interface FileReader {
  kind: "file";
  modality: "image";
  extensions: string[];              // [".safetensors"]
  open(source: ByteSource, signal?: AbortSignal): Promise<TensorEntry[]>;
}

interface FolderReader {
  kind: "folder";
  modality: "image";
  id: string;                        // "diffusers"
  recognises(dir: FileSystemDirectoryHandle): Promise<boolean>;   // e.g. has model_index.json
  open(dir: FileSystemDirectoryHandle, signal?: AbortSignal): Promise<FolderIndex>;
}

interface FolderIndex {
  className?: string;                              // model_index.json _class_name
  groups: { path: string; config?: unknown; entries: TensorEntry[] }[];  // per subfolder
}

type SourceIndex = {
  entries: TensorEntry[];            // all tensors, combined across sources (headers only)
  folders: FolderIndex[];
};

function registerReader(r: FileReader | FolderReader): void;
function indexSources(sources: ImageModelSource[], modality: "image"): Promise<SourceIndex>;
```

`indexSources`: for each directory handle, the first recognising folder reader wins; otherwise its
direct child files are indexed with file readers. Files use the reader for their extension
(`no-reader` if none). `.safetensors`: read 8-byte LE header length, parse JSON header, skip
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

## Coverage (used by discovery and addModel verification)

```ts
function resolveCoverage(component: Component, index: SourceIndex): ComponentStatus;  // protocol type
```

For each scheme in order: collect entries the scheme matches (restricted to its `folder` for
folder sources). First scheme with ≥1 match decides: all manifest names present with compatible
shape (after `transform`) → `located`; else `mismatch`. Matches from two different sources →
`conflict`. No scheme matches → `missing` with the component's `downloads`.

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
