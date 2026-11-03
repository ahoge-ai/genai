import type { FileLocation } from "../../../../protocol";
import type { Root } from "../../../roots";
import type { ByteSource } from "../byte-source";

export type TensorDataType = MLOperandDataType | "bfloat16" | "float64";

export interface TensorEntry {
  name: string;
  dataType: TensorDataType;
  shape: number[];
  /** Absolute byte offset within `source`. */
  offset: number;
  length: number;
  source: ByteSource;
  /** The file holding the tensor; entries in different files conflict. */
  location: FileLocation;
  /** Subfolder group within a folder source (e.g. "unet"); undefined for single files. */
  group?: string;
}

export interface FileReader {
  kind: "file";
  modality: "image";
  extensions: string[];
  open(source: ByteSource, location: FileLocation, signal?: AbortSignal): Promise<TensorEntry[]>;
}

export interface FolderGroup {
  path: string;
  config?: unknown;
  entries: TensorEntry[];
}

export interface FolderIndex {
  readerId: string;
  /** `model_index.json` `_class_name`. */
  className?: string;
  groups: FolderGroup[];
}

export interface FolderReader {
  kind: "folder";
  modality: "image";
  id: string;
  recognises(dir: FileSystemDirectoryHandle): Promise<boolean>;
  open(dir: FileSystemDirectoryHandle, root: Root, signal?: AbortSignal): Promise<FolderIndex>;
}

/** Metadata-only view of one source: an imported file or folder, or a download. */
export interface SourceIndex {
  location: FileLocation;
  /** Tensors (headers only). */
  entries: TensorEntry[];
  folders: FolderIndex[];
  /** Relative paths of the files available in the source (for file components). */
  files: string[];
  readFile(path: string): Promise<Blob | undefined>;
  locate(path: string): FileLocation;
}
