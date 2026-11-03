import { HostError } from "../../../../protocol";
import { throwIfAborted } from "../../runtime/scheduling";
import { fileSource } from "../byte-source";
import { fileReaderFor } from "./index";
import type { FolderGroup, FolderReader } from "./types";

/**
 * Diffusers pipeline folders: `model_index.json` (`_class_name`) plus one subfolder per component,
 * each with a `config.json` and weight files. Only headers are read. When a subfolder has both
 * `x.safetensors` and `x.fp16.safetensors`, the fp16 file is indexed.
 */
export const diffusersReader: FolderReader = {
  kind: "folder",
  modality: "image",
  id: "diffusers",

  async recognises(dir) {
    try {
      await dir.getFileHandle("model_index.json");
      return true;
    } catch {
      return false;
    }
  },

  async open(dir, root, signal) {
    const index = await readJson(await dir.getFileHandle("model_index.json"), "model_index.json");
    const className = typeof index._class_name === "string" ? index._class_name : undefined;

    const groups: FolderGroup[] = [];
    for await (const [name, child] of dir.entries()) {
      throwIfAborted(signal);
      if (child.kind !== "directory") continue;
      const files: string[] = [];
      for await (const [file, handle] of child.entries()) if (handle.kind === "file") files.push(file);

      const config = files.includes("config.json")
        ? await readJson(await child.getFileHandle("config.json"), `${name}/config.json`)
        : undefined;
      const weights = preferFp16(files.filter((f) => fileReaderFor(f, "image")));
      const entries = [];
      for (const file of weights) {
        const path = `${name}/${file}`;
        const source = await fileSource(await child.getFileHandle(file), path);
        const found = await fileReaderFor(file, "image")!.open(source, root.locate(path), signal);
        entries.push(...found.map((e) => ({ ...e, group: name })));
      }
      if (config || entries.length) groups.push({ path: name, config, entries });
    }
    groups.sort((a, b) => a.path.localeCompare(b.path));
    return { readerId: "diffusers", className, groups };
  },
};

/** Drop `x.ext` when `x.fp16.ext` is also present. */
export function preferFp16(files: string[]): string[] {
  return files.filter((f) => !files.includes(f.replace(/\.([^.]+)$/, ".fp16.$1"))).sort();
}

async function readJson(handle: FileSystemFileHandle, path: string): Promise<Record<string, unknown>> {
  try {
    const json = JSON.parse(await (await handle.getFile()).text());
    if (json && typeof json === "object") return json;
  } catch {
    // fall through
  }
  throw new HostError("corrupt-file", `${path} is not valid JSON`, { file: path });
}
