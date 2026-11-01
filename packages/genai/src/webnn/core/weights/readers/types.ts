import type { ImageModelSource } from "../../../../protocol";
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
  location: EntryLocation;
}

/** Where an entry came from, for building protocol `ComponentLocation`s and detecting conflicts. */
export interface EntryLocation {
  root: ImageModelSource;
  /** Relative file path within a folder root; undefined for file roots. */
  path?: string;
  /** Subfolder group within a folder root (e.g. "unet"); undefined otherwise. */
  group?: string;
  /** Identifies the physical file; two entries with different keys come from different sources. */
  key: string;
}

export interface FileReader {
  kind: "file";
  modality: "image";
  extensions: string[];
  open(source: ByteSource, location: EntryLocation, signal?: AbortSignal): Promise<TensorEntry[]>;
}

export interface FolderGroup {
  path: string;
  config?: unknown;
  entries: TensorEntry[];
}

export interface FolderIndex {
  readerId: string;
  root: ImageModelSource;
  className?: string;
  groups: FolderGroup[];
}

export interface FolderReader {
  kind: "folder";
  modality: "image";
  id: string;
  recognises(dir: FileSystemDirectoryHandle): Promise<boolean>;
  open(dir: FileSystemDirectoryHandle, root: ImageModelSource, signal?: AbortSignal): Promise<FolderIndex>;
}

export interface SourceIndex {
  /** All tensors, combined across sources (headers only). */
  entries: TensorEntry[];
  folders: FolderIndex[];
}
