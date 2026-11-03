import { HostError, type ImageModelConfiguration } from "../protocol";

export const FORMAT_VERSION = 1;

export type StoredConfiguration =
  | { id: string; configuration: ImageModelConfiguration }
  | { id: string; invalid: string; configuration?: Partial<ImageModelConfiguration> };

/** `models/<id>.json`: model configurations as files in the app directory. */
export class ModelsDir {
  constructor(private readonly dir: FileSystemDirectoryHandle) {}

  async list(): Promise<StoredConfiguration[]> {
    const out: StoredConfiguration[] = [];
    for await (const [name, handle] of this.dir.entries()) {
      if (handle.kind !== "file" || !name.endsWith(".json")) continue;
      out.push(await this.parse(name.slice(0, -5), handle));
    }
    return out.sort((a, b) => a.id.localeCompare(b.id));
  }

  async get(id: string): Promise<StoredConfiguration | undefined> {
    try {
      return await this.parse(id, await this.dir.getFileHandle(`${id}.json`));
    } catch (err) {
      if (err instanceof DOMException && err.name === "NotFoundError") return undefined;
      throw err;
    }
  }

  /** Write a new configuration; the id is the slug of its name, de-duplicated with a suffix. */
  async add(configuration: ImageModelConfiguration): Promise<string> {
    const taken = new Set((await this.list()).map((c) => c.id));
    const base = slug(configuration.name);
    let id = base;
    for (let i = 2; taken.has(id); i++) id = `${base}-${i}`;
    await this.write(id, configuration);
    return id;
  }

  async write(id: string, configuration: ImageModelConfiguration): Promise<void> {
    try {
      const file = await this.dir.getFileHandle(`${id}.json`, { create: true });
      const writable = await file.createWritable();
      await writable.write(JSON.stringify({ version: FORMAT_VERSION, ...configuration }, null, 2) + "\n");
      await writable.close();
    } catch (err) {
      throw new HostError("write-failed", `Could not write models/${id}.json: ${(err as Error).message}`, { id });
    }
  }

  async delete(id: string): Promise<void> {
    try {
      await this.dir.removeEntry(`${id}.json`);
    } catch (err) {
      if (err instanceof DOMException && err.name === "NotFoundError") {
        throw new HostError("unknown-model", `No model with id ${id}`, { id });
      }
      throw err;
    }
  }

  private async parse(id: string, handle: FileSystemFileHandle): Promise<StoredConfiguration> {
    let json: unknown;
    try {
      json = JSON.parse(await (await handle.getFile()).text());
    } catch {
      return { id, invalid: "The configuration file is not valid JSON" };
    }
    const problem = validate(json);
    if (problem) return { id, invalid: problem, configuration: json as Partial<ImageModelConfiguration> };
    const { version: _, ...configuration } = json as ImageModelConfiguration & { version: number };
    return { id, configuration };
  }
}

function validate(json: unknown): string | undefined {
  if (!json || typeof json !== "object") return "The configuration is not an object";
  const c = json as Record<string, unknown>;
  if (c.version !== FORMAT_VERSION) return `Unsupported configuration version ${String(c.version)}`;
  if (typeof c.name !== "string") return "The configuration has no name";
  if (typeof c.pipeline !== "string") return "The configuration has no pipeline";
  if (!c.components || typeof c.components !== "object") return "The configuration has no components";
  for (const [id, value] of Object.entries(c.components)) {
    const l = value as { location?: { type?: unknown; path?: unknown; id?: unknown }; scheme?: unknown };
    const ok =
      typeof l?.scheme === "string" &&
      typeof l.location?.path === "string" &&
      (l.location.type === "app" || (l.location.type === "import" && typeof l.location.id === "string"));
    if (!ok) return `Component "${id}" has an invalid location`;
  }
  return undefined;
}

export function slug(name: string): string {
  const s = name
    .normalize("NFKD")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return s || "model";
}
