import "fake-indexeddb/auto";
import { indexedDbStore, memoryStore, Roots } from "../../../src/webnn/roots";
import { fakeDirectory, fakeFile } from "../../helpers/fs-handles";

// Fake handles lose their methods when IndexedDB structured-clones them (real handles do not),
// so Roots is tested over the memory store and the IndexedDB store separately.
const roots = () => new Roots(memoryStore());

describe("Roots", () => {
  it("persists handles in IndexedDB", async () => {
    const store = indexedDbStore("roots-test");
    const handle = { kind: "directory", name: "genai" } as unknown as FileSystemDirectoryHandle;
    await store.set("app", handle);
    await store.set("import:a", handle);
    const reopened = indexedDbStore("roots-test");
    expect(await reopened.get("app")).toEqual(handle);
    expect((await reopened.keys()).sort()).toEqual(["app", "import:a"]);
    await reopened.delete("import:a");
    expect(await reopened.keys()).toEqual(["app"]);
  });

  it("shares the app directory across instances over one store", async () => {
    const store = memoryStore();
    const app = fakeDirectory("genai");
    await new Roots(store).setAppDirectory(app);
    expect(await new Roots(store).appDirectory()).toBe(app);
  });

  it("registers a new import and reuses its id for the same entry", async () => {
    const r = roots();
    const file = fakeFile("model.safetensors", "x");
    const first = await r.register(file);
    expect(first).toMatchObject({ type: "import", path: "" });
    expect(await r.register(file)).toEqual(first);
    const other = await r.register(fakeFile("other.safetensors", "y"));
    expect(other).not.toEqual(first);
    expect(await r.importIds()).toHaveLength(2);
  });

  it("registers picks inside the app directory as app locations", async () => {
    const r = roots();
    const app = fakeDirectory("genai", { downloads: { models: { "vae.safetensors": "v" } } });
    await r.setAppDirectory(app);
    const downloads = await app.getDirectoryHandle("downloads");
    const vae = await (await downloads.getDirectoryHandle("models")).getFileHandle("vae.safetensors");
    expect(await r.register(vae)).toEqual({ type: "app", path: "downloads/models/vae.safetensors" });
    expect(await r.importIds()).toHaveLength(0);
  });

  it("resolves locations, and returns null for unknown imports or missing paths", async () => {
    const r = roots();
    const folder = fakeDirectory("sd15", { unet: { "config.json": "{}" } });
    const location = await r.register(folder);
    const root = await r.rootFor({ ...location, path: "unet/config.json" });
    expect(root?.handle.name).toBe("config.json");
    expect(root?.locate("")).toEqual({ ...location, path: "unet/config.json" });
    expect(await r.rootFor({ ...location, path: "vae" })).toBeNull();
    expect(await r.rootFor({ type: "import", id: "unknown", path: "" })).toBeNull();
  });

  it("forgets unreferenced imports", async () => {
    const r = roots();
    const a = await r.register(fakeFile("a.safetensors", "a"));
    await r.register(fakeFile("b.safetensors", "b"));
    await r.forgetUnreferenced(new Set([a.type === "import" ? a.id : ""]));
    expect(await r.importIds()).toEqual([a.type === "import" ? a.id : ""]);
  });

  it("reports import permission", async () => {
    const r = roots();
    const file = fakeFile("a.safetensors", "a");
    const location = await r.register(file);
    (file as unknown as { permission: PermissionState }).permission = "prompt";
    expect(await r.permission(location)).toBe("prompt");
  });
});
