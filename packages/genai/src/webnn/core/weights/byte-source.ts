import { throwIfAborted } from "../runtime/scheduling";

export interface ByteSource {
  /** Display name / relative path. */
  name: string;
  size: number;
  read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
}

export function blobSource(blob: Blob, name: string): ByteSource {
  return {
    name,
    size: blob.size,
    async read(offset, length, signal) {
      throwIfAborted(signal);
      return new Uint8Array(await blob.slice(offset, offset + length).arrayBuffer());
    },
  };
}

export async function fileSource(handle: FileSystemFileHandle, name = handle.name): Promise<ByteSource> {
  return blobSource(await handle.getFile(), name);
}
