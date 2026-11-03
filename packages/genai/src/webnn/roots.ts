import type { FileLocation } from "../protocol";

type Handle = FileSystemFileHandle | FileSystemDirectoryHandle;

/** An import or the app directory, plus how to name locations under it. */
export interface Root {
  handle: Handle;
  locate(path: string): FileLocation;
}

/** Persists only handles (R17): the app directory and `import id → handle`. */
export interface HandleStore {
  get(key: string): Promise<Handle | undefined>;
  set(key: string, handle: Handle): Promise<void>;
  delete(key: string): Promise<void>;
  keys(): Promise<string[]>;
}

const APP = "app";
const IMPORT = "import:";

export function joinPath(...parts: string[]): string {
  return parts.filter(Boolean).join("/");
}

/**
 * The app directory and imports: registers picked handles as `FileLocation`s and resolves
 * locations back to handles. Imports are referenced in place, never copied or scanned.
 */
export class Roots {
  constructor(private readonly store: HandleStore = indexedDbStore()) {}

  async appDirectory(): Promise<FileSystemDirectoryHandle | undefined> {
    return (await this.store.get(APP)) as FileSystemDirectoryHandle | undefined;
  }

  async setAppDirectory(handle: FileSystemDirectoryHandle): Promise<void> {
    await this.store.set(APP, handle);
  }

  async importHandle(id: string): Promise<Handle | undefined> {
    return this.store.get(IMPORT + id);
  }

  async importIds(): Promise<string[]> {
    return (await this.store.keys()).filter((k) => k.startsWith(IMPORT)).map((k) => k.slice(IMPORT.length));
  }

  /**
   * Inside the app directory → `app` location; the same entry as a stored import → that id (the
   * stored handle is replaced); otherwise a new import.
   */
  async register(handle: Handle): Promise<FileLocation> {
    const app = await this.appDirectory();
    const inside = app ? await app.resolve(handle) : null;
    if (inside) return { type: "app", path: inside.join("/") };

    for (const id of await this.importIds()) {
      const stored = await this.importHandle(id);
      if (stored && stored.kind === handle.kind && (await stored.isSameEntry(handle))) {
        await this.store.set(IMPORT + id, handle);
        return { type: "import", id, path: "" };
      }
    }
    const id = crypto.randomUUID();
    await this.store.set(IMPORT + id, handle);
    return { type: "import", id, path: "" };
  }

  /** Resolve a location to a handle; null when the import is unknown or the path is gone. */
  async rootFor(location: FileLocation): Promise<Root | null> {
    const base = location.type === "app" ? await this.appDirectory() : await this.importHandle(location.id);
    if (!base) return null;
    const handle = await walk(base, location.path);
    if (!handle) return null;
    return {
      handle,
      locate: (path) =>
        location.type === "app"
          ? { type: "app", path: joinPath(location.path, path) }
          : { type: "import", id: location.id, path: joinPath(location.path, path) },
    };
  }

  /** Read permission state of an import's root handle (app directory: read/write). */
  async permission(location: FileLocation): Promise<PermissionState | "unknown"> {
    if (location.type === "app") {
      const app = await this.appDirectory();
      return app ? app.queryPermission({ mode: "readwrite" }) : "unknown";
    }
    const handle = await this.importHandle(location.id);
    return handle ? handle.queryPermission({ mode: "read" }) : "unknown";
  }

  /** Drop imports no configuration references (abandoned imports, unused replacement picks). */
  async forgetUnreferenced(referenced: Set<string>): Promise<void> {
    for (const id of await this.importIds()) if (!referenced.has(id)) await this.store.delete(IMPORT + id);
  }
}

/** Walk a `/`-separated relative path; `""` is the handle itself. */
export async function walk(base: Handle, path: string): Promise<Handle | null> {
  if (!path) return base;
  if (base.kind !== "directory") return null;
  const parts = path.split("/");
  let dir = base;
  try {
    for (const part of parts.slice(0, -1)) dir = await dir.getDirectoryHandle(part);
    const last = parts.at(-1)!;
    try {
      return await dir.getDirectoryHandle(last);
    } catch {
      return await dir.getFileHandle(last);
    }
  } catch {
    return null;
  }
}

/** Get or create a nested directory. */
export async function ensureDirectory(base: FileSystemDirectoryHandle, path: string): Promise<FileSystemDirectoryHandle> {
  let dir = base;
  for (const part of path.split("/").filter(Boolean)) dir = await dir.getDirectoryHandle(part, { create: true });
  return dir;
}

export function indexedDbStore(name = "genai-browser-host"): HandleStore {
  const STORE = "handles";
  let db: Promise<IDBDatabase> | undefined;
  const open = () =>
    (db ??= new Promise((resolve, reject) => {
      const request = indexedDB.open(name, 1);
      request.onupgradeneeded = () => request.result.createObjectStore(STORE);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    }));
  const run = async <T>(mode: IDBTransactionMode, fn: (store: IDBObjectStore) => IDBRequest): Promise<T> => {
    const store = (await open()).transaction(STORE, mode).objectStore(STORE);
    return new Promise<T>((resolve, reject) => {
      const request = fn(store);
      request.onsuccess = () => resolve(request.result as T);
      request.onerror = () => reject(request.error);
    });
  };
  return {
    get: (key) => run("readonly", (s) => s.get(key)),
    set: async (key, handle) => void (await run("readwrite", (s) => s.put(handle, key))),
    delete: async (key) => void (await run("readwrite", (s) => s.delete(key))),
    keys: async () => (await run<IDBValidKey[]>("readonly", (s) => s.getAllKeys())).map(String),
  };
}

/** In-memory store for hosts without IndexedDB and for tests. */
export function memoryStore(): HandleStore {
  const map = new Map<string, Handle>();
  return {
    get: async (key) => map.get(key),
    set: async (key, handle) => void map.set(key, handle),
    delete: async (key) => void map.delete(key),
    keys: async () => [...map.keys()],
  };
}
