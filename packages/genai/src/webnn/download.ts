import { HostError, type DefaultSource, type FileLocation } from "../protocol";
import { throwIfAborted } from "./core/runtime/scheduling";
import { fileSource } from "./core/weights/byte-source";
import type { Downloads } from "./core/weights/coverage";
import { fileReaderFor, type FolderGroup, type SourceIndex, type TensorEntry } from "./core/weights/readers";
import { ensureDirectory, joinPath, walk } from "./roots";

export const DOWNLOADS = "downloads/models";

/** `downloads/models/<org>/<repo>` (one revision per repo). */
export function downloadPath(source: DefaultSource): string {
  return joinPath(DOWNLOADS, source.repo);
}

export function fileUrl(source: DefaultSource, path: string): string {
  const rev = encodeURIComponent(source.revision ?? "main");
  return `https://huggingface.co/${source.repo}/resolve/${rev}/${path.split("/").map(encodeURIComponent).join("/")}`;
}

/** File sizes via `HEAD` (LFS files report their size in `x-linked-size`). */
export async function lookupSizes(
  source: DefaultSource,
  files: string[],
  fetchFn: typeof fetch,
  signal?: AbortSignal,
): Promise<{ path: string; bytes?: number }[]> {
  return Promise.all(
    files.map(async (path) => {
      try {
        const res = await fetchFn(fileUrl(source, path), { method: "HEAD", signal });
        const size = Number(res.headers.get("x-linked-size") ?? res.headers.get("content-length"));
        return { path, bytes: res.ok && size > 0 ? size : undefined };
      } catch (err) {
        throwIfAborted(signal);
        void err;
        return { path };
      }
    }),
  );
}

export interface DownloadProgress {
  path: string;
  bytes: number;
  totalBytes?: number;
}

/**
 * Stream each file into `downloads/models/<org>/<repo>/<path>`. Writes go through
 * `createWritable()`, which only replaces the file on `close()`; on cancel or failure the stream is
 * aborted and the (empty) entry removed, so no partial file remains.
 */
export async function downloadFiles(
  app: FileSystemDirectoryHandle,
  source: DefaultSource,
  files: { path: string; bytes?: number }[],
  options: { fetch: typeof fetch; signal?: AbortSignal; onProgress?: (p: DownloadProgress) => void },
): Promise<void> {
  const { signal } = options;
  for (const file of files) {
    throwIfAborted(signal);
    let res: Response;
    try {
      res = await options.fetch(fileUrl(source, file.path), { signal });
    } catch (err) {
      throwIfAborted(signal);
      throw new HostError("download-failed", `Could not download ${file.path}: ${(err as Error).message}`, {
        repo: source.repo,
        path: file.path,
      });
    }
    if (!res.ok || !res.body) {
      throw new HostError("download-failed", `Could not download ${file.path}: HTTP ${res.status}`, {
        repo: source.repo,
        path: file.path,
        status: res.status,
      });
    }
    const totalBytes = file.bytes ?? (Number(res.headers.get("content-length")) || undefined);

    const parts = joinPath(downloadPath(source), file.path).split("/");
    const name = parts.pop()!;
    let dir: FileSystemDirectoryHandle;
    let writable: FileSystemWritableFileStream;
    try {
      dir = await ensureDirectory(app, parts.join("/"));
      writable = await (await dir.getFileHandle(name, { create: true })).createWritable();
    } catch (err) {
      await res.body.cancel().catch(() => {});
      throw writeFailed(file.path, err);
    }

    let bytes = 0;
    const reader = res.body.getReader();
    try {
      while (true) {
        throwIfAborted(signal);
        let chunk: ReadableStreamReadResult<Uint8Array>;
        try {
          chunk = await reader.read();
        } catch (err) {
          throwIfAborted(signal);
          throw new HostError("download-failed", `Download of ${file.path} failed: ${(err as Error).message}`, {
            repo: source.repo,
            path: file.path,
          });
        }
        if (chunk.done) break;
        try {
          await writable.write(chunk.value as Uint8Array<ArrayBuffer>);
        } catch (err) {
          throw writeFailed(file.path, err);
        }
        bytes += chunk.value.length;
        options.onProgress?.({ path: file.path, bytes, totalBytes });
      }
      try {
        await writable.close();
      } catch (err) {
        throw writeFailed(file.path, err);
      }
    } catch (err) {
      await reader.cancel().catch(() => {});
      await writable.abort().catch(() => {});
      await dir.removeEntry(name).catch(() => {});
      throw err;
    }
  }
}

function writeFailed(path: string, err: unknown): HostError {
  return new HostError("write-failed", `Could not write ${path}: ${(err as Error).message}`, { path });
}

/** Downloads in the app directory, checked by exact path (never scanned). */
export function appDownloads(app: FileSystemDirectoryHandle): Downloads {
  return {
    async has(source, files) {
      for (const file of files) {
        const found = await walk(app, joinPath(downloadPath(source), file));
        if (found?.kind !== "file") return false;
      }
      return true;
    },

    /**
     * Index the listed files directly: `.safetensors` headers grouped per subfolder with that
     * subfolder's `config.json`. Not the diffusers reader: `model_index.json` is never downloaded.
     */
    async index(source, files) {
      const base = downloadPath(source);
      const locate = (path: string): FileLocation => ({ type: "app", path: joinPath(base, path) });
      const read = async (path: string) => {
        const found = await walk(app, joinPath(base, path));
        return found?.kind === "file" ? found.getFile() : undefined;
      };

      const entries: TensorEntry[] = [];
      const groups = new Map<string, FolderGroup>();
      for (const path of files) {
        const reader = fileReaderFor(path, "image");
        if (!reader) continue;
        const handle = (await walk(app, joinPath(base, path))) as FileSystemFileHandle;
        const folder = path.split("/").slice(0, -1).join("/");
        const group = folder || undefined;
        const found = (await reader.open(await fileSource(handle, path), locate(path))).map((e) => ({ ...e, group }));
        entries.push(...found);
        if (group) {
          if (!groups.has(group)) {
            const config = files.includes(`${group}/config.json`) ? await read(`${group}/config.json`) : undefined;
            groups.set(group, { path: group, config: config ? JSON.parse(await config.text()) : undefined, entries: [] });
          }
          groups.get(group)!.entries.push(...found);
        }
      }
      const index: SourceIndex = {
        location: locate(""),
        entries,
        folders: groups.size ? [{ readerId: "downloads", groups: [...groups.values()] }] : [],
        files,
        readFile: read,
        locate,
      };
      return index;
    },
  };
}
