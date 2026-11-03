import { HostError } from "../../../../protocol";
import { joinPath, walk, type Root } from "../../../roots";
import { throwIfAborted } from "../../runtime/scheduling";
import { fileSource } from "../byte-source";
import { safetensorsReader } from "./safetensors";
import type { FileReader, FolderReader, SourceIndex, TensorEntry } from "./types";

export * from "./types";

const fileReaders: FileReader[] = [safetensorsReader];
const folderReaders: FolderReader[] = [];

export function registerReader(reader: FileReader | FolderReader): void {
  if (reader.kind === "file") fileReaders.push(reader);
  else folderReaders.push(reader);
}

export function fileReaderFor(name: string, modality: "image"): FileReader | undefined {
  const lower = name.toLowerCase();
  return fileReaders.find((r) => r.modality === modality && r.extensions.some((ext) => lower.endsWith(ext)));
}

/**
 * Index one imported file or folder (FR-010): a file uses the reader for its extension; a folder
 * the first folder reader that recognises it. Anything else is `no-reader`. Metadata only.
 */
export async function indexSource(root: Root, modality: "image", signal?: AbortSignal): Promise<SourceIndex> {
  const { handle } = root;
  if (handle.kind === "file") {
    const reader = fileReaderFor(handle.name, modality);
    if (!reader) throw new HostError("no-reader", `No reader for ${handle.name}`, { file: handle.name });
    return fileIndex(root, handle, await reader.open(await fileSource(handle), root.locate(""), signal));
  }

  for (const reader of folderReaders) {
    if (reader.modality !== modality || !(await reader.recognises(handle))) continue;
    const folder = await reader.open(handle, root, signal);
    return {
      ...directoryAccess(root, handle, await listFiles(handle, signal)),
      entries: folder.groups.flatMap((g) => g.entries),
      folders: [folder],
    };
  }
  throw new HostError("no-reader", `${handle.name} is not a recognised model folder`, { folder: handle.name });
}

/**
 * Index a picked or configured component location: a file with its reader (any other file is
 * listed for file components), or a folder's direct model files (`*.fp16.*` preferred when both
 * exist) tagged with `group` so folder naming schemes see them.
 */
export async function indexComponentRoot(
  root: Root,
  modality: "image",
  options: { group?: string; signal?: AbortSignal } = {},
): Promise<SourceIndex> {
  const { handle } = root;
  const { group, signal } = options;
  if (handle.kind === "file") {
    const reader = fileReaderFor(handle.name, modality);
    const entries = reader ? await reader.open(await fileSource(handle), root.locate(""), signal) : [];
    return fileIndex(root, handle, entries.map((e) => ({ ...e, group })));
  }

  const files = await listFiles(handle, signal);
  const direct = files.filter((f) => !f.includes("/") && fileReaderFor(f, modality));
  const preferred = direct.filter((f) => !direct.includes(f.replace(/\.([^.]+)$/, ".fp16.$1")));
  const entries: TensorEntry[] = [];
  for (const name of preferred) {
    throwIfAborted(signal);
    const file = await handle.getFileHandle(name);
    const found = await fileReaderFor(name, modality)!.open(await fileSource(file, name), root.locate(name), signal);
    entries.push(...found.map((e) => ({ ...e, group })));
  }
  return { ...directoryAccess(root, handle, files), entries, folders: [] };
}

function fileIndex(root: Root, handle: FileSystemFileHandle, entries: TensorEntry[]): SourceIndex {
  return {
    location: root.locate(""),
    entries,
    folders: [],
    files: [handle.name],
    readFile: async (path) => (path === handle.name ? handle.getFile() : undefined),
    // A file root's only file is itself.
    locate: () => root.locate(""),
  };
}

function directoryAccess(root: Root, dir: FileSystemDirectoryHandle, files: string[]) {
  return {
    location: root.locate(""),
    files,
    readFile: async (path: string) => {
      const found = await walk(dir, path);
      return found?.kind === "file" ? found.getFile() : undefined;
    },
    locate: (path: string) => root.locate(path),
  };
}

/** All file paths under a directory, relative to it. */
export async function listFiles(dir: FileSystemDirectoryHandle, signal?: AbortSignal, prefix = ""): Promise<string[]> {
  const out: string[] = [];
  for await (const [name, child] of dir.entries()) {
    throwIfAborted(signal);
    const path = joinPath(prefix, name);
    if (child.kind === "file") out.push(path);
    else out.push(...(await listFiles(child, signal, path)));
  }
  return out.sort();
}
