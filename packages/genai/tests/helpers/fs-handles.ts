/** In-memory fakes of File System Access handles for Node tests. */

type Tree = { [name: string]: Uint8Array | string | Tree };

export class FakeFileHandle {
  readonly kind = "file" as const;
  permission: PermissionState = "granted";
  deleted = false;
  constructor(
    readonly name: string,
    public data: Uint8Array,
  ) {}
  async getFile(): Promise<File> {
    if (this.deleted) throw new DOMException("not found", "NotFoundError");
    return new File([this.data as BlobPart], this.name);
  }
  async queryPermission() {
    return this.permission;
  }
  async requestPermission() {
    this.permission = "granted";
    return this.permission;
  }
  async isSameEntry(other: unknown) {
    return other === this;
  }
}

export class FakeDirectoryHandle {
  readonly kind = "directory" as const;
  permission: PermissionState = "granted";
  readonly children = new Map<string, FakeFileHandle | FakeDirectoryHandle>();
  constructor(readonly name: string) {}

  async *entries(): AsyncIterableIterator<[string, FakeFileHandle | FakeDirectoryHandle]> {
    yield* this.children.entries();
  }
  async getFileHandle(name: string, options?: { create?: boolean }) {
    let child = this.children.get(name);
    if (!child && options?.create) this.children.set(name, (child = new FakeFileHandle(name, new Uint8Array())));
    if (!(child instanceof FakeFileHandle)) throw new DOMException(`${name} not found`, "NotFoundError");
    return child;
  }
  async getDirectoryHandle(name: string, options?: { create?: boolean }) {
    let child = this.children.get(name);
    if (!child && options?.create) this.children.set(name, (child = new FakeDirectoryHandle(name)));
    if (!(child instanceof FakeDirectoryHandle)) throw new DOMException(`${name} not found`, "NotFoundError");
    return child;
  }
  async queryPermission() {
    return this.permission;
  }
  async requestPermission() {
    this.permission = "granted";
    return this.permission;
  }
}

export function fakeFile(name: string, data: Uint8Array | string): FileSystemFileHandle {
  const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
  return new FakeFileHandle(name, bytes) as unknown as FileSystemFileHandle;
}

export function fakeDirectory(name: string, tree: Tree): FileSystemDirectoryHandle {
  const dir = new FakeDirectoryHandle(name);
  for (const [child, value] of Object.entries(tree)) {
    if (value instanceof Uint8Array || typeof value === "string") {
      dir.children.set(child, fakeFile(child, value) as unknown as FakeFileHandle);
    } else {
      dir.children.set(child, fakeDirectory(child, value) as unknown as FakeDirectoryHandle);
    }
  }
  return dir as unknown as FileSystemDirectoryHandle;
}

/** Build a .safetensors file. Tensor data is zero-filled unless provided. */
export function makeSafetensors(
  tensors: Record<string, { dtype: string; shape: number[]; data?: Uint8Array }>,
): Uint8Array {
  const sizes: Record<string, number> = { F16: 2, BF16: 2, F32: 4, I32: 4, I64: 8 };
  const header: Record<string, unknown> = { __metadata__: { format: "pt" } };
  const blobs: Uint8Array[] = [];
  let offset = 0;
  for (const [name, t] of Object.entries(tensors)) {
    const length = t.shape.reduce((a, b) => a * b, 1) * sizes[t.dtype];
    const data = t.data ?? new Uint8Array(length);
    header[name] = { dtype: t.dtype, shape: t.shape, data_offsets: [offset, offset + length] };
    blobs.push(data);
    offset += length;
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  let pos = 8 + json.length;
  for (const b of blobs) {
    out.set(b, pos);
    pos += b.length;
  }
  return out;
}
