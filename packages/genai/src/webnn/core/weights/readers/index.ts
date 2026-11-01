import { HostError } from "../../../../protocol";
import type { ImageModelSource } from "../../../../protocol";
import { fileSource } from "../byte-source";
import { safetensorsReader } from "./safetensors";
import type { FileReader, FolderReader, SourceIndex } from "./types";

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
 * Index sources by reading metadata only. Folders go to the first recognising folder reader, else
 * their direct child files are indexed; files use the reader for their extension.
 */
export async function indexSources(
  sources: ImageModelSource[],
  modality: "image",
  signal?: AbortSignal,
): Promise<SourceIndex> {
  const index: SourceIndex = { entries: [], folders: [] };
  for (const source of sources) {
    if (source.kind !== "handle") {
      throw new HostError("no-reader", `The browser host only accepts file handles (got "${source.kind}")`);
    }
    const handle = source.handle;
    if (handle.kind === "file") {
      const reader = fileReaderFor(handle.name, modality);
      if (!reader) throw new HostError("no-reader", `No reader for ${handle.name}`, { file: handle.name });
      const bytes = await fileSource(handle);
      index.entries.push(...(await reader.open(bytes, { root: source, key: handle.name }, signal)));
      continue;
    }

    let folderReader: FolderReader | undefined;
    for (const r of folderReaders) {
      if (r.modality === modality && (await r.recognises(handle))) {
        folderReader = r;
        break;
      }
    }
    if (folderReader) {
      const folder = await folderReader.open(handle, source, signal);
      index.folders.push(folder);
      for (const group of folder.groups) index.entries.push(...group.entries);
      continue;
    }

    let matched = false;
    for await (const [name, child] of handle.entries()) {
      if (child.kind !== "file") continue;
      const reader = fileReaderFor(name, modality);
      if (!reader) continue;
      matched = true;
      const bytes = await fileSource(child, name);
      const key = `${handle.name}/${name}`;
      index.entries.push(...(await reader.open(bytes, { root: source, path: name, key }, signal)));
    }
    if (!matched) throw new HostError("no-reader", `No readable model files in ${handle.name}`, { folder: handle.name });
  }
  return index;
}
