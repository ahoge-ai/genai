import type { ImportEvent, ImportResult } from "../../../src/protocol";
import { BrowserImageHost } from "../../../src/webnn/host";
import { fakeDirectory, fakeFile, makeSafetensors, readFake } from "../../helpers/fs-handles";
import { drive, initialized, makeHost, requests, stubCheckpoint, stubPipeline, terminal } from "../../helpers/host";

const handle = (h: FileSystemFileHandle | FileSystemDirectoryHandle) => ({ kind: "handle" as const, handle: h });
const result = (events: ImportEvent[]): ImportResult => {
  const last = terminal(events);
  if (last.type !== "done") throw new Error(JSON.stringify(last));
  return last.result;
};
const accept = (host: BrowserImageHost, picks: Record<string, FileSystemFileHandle | FileSystemDirectoryHandle> = {}) =>
  (r: Parameters<NonNullable<Parameters<typeof drive>[2]>>[0]) => {
    if (r.kind === "confirm-download") return { kind: "confirm-download" as const, confirmed: true as const };
    if (r.kind === "select-files" && picks[r.component.id]) return { kind: "select-files" as const, source: handle(picks[r.component.id]) };
    void host;
    return { kind: "declined" as const };
  };

describe("initialize", () => {
  it("asks for an app directory on first use and creates its layout", async () => {
    const { host, app } = makeHost();
    expect((await host.describe()).initialized).toBe(false);
    const events = await drive(host, host.initialize(), () => ({ kind: "select-directory", source: handle(app) }));
    expect(requests(events).map((r) => r.kind)).toEqual(["select-directory"]);
    expect(terminal(events)).toEqual({ type: "ready", appDirectory: { name: "genai" } });
    expect((await host.describe()).initialized).toBe(true);
    const names = [...(app as unknown as { children: Map<string, unknown> }).children.keys()];
    expect(names.sort()).toEqual(["downloads", "models"]);
  });

  it("reuses the stored app directory and asks for permission when needed", async () => {
    const { handles, app } = await initialized();
    (app as unknown as { permission: PermissionState }).permission = "prompt";
    const { host } = makeHost({ handles, app });
    const events = await drive(host, host.initialize(), () => ({ kind: "permission", granted: true }));
    expect(requests(events)).toMatchObject([{ kind: "permission", target: { type: "app" } }]);
    expect(terminal(events).type).toBe("ready");
  });

  it("fails with declined when no directory is chosen", async () => {
    const { host } = makeHost();
    expect(terminal(await drive(host, host.initialize()))).toMatchObject({ type: "error", error: { code: "declined" } });
  });

  it("guards every other method until ready", async () => {
    const { host } = makeHost();
    await expect(host.listModels()).rejects.toMatchObject({ code: "not-initialized" });
    const events = await drive(host, host.importModel(handle(fakeFile("m.safetensors", stubCheckpoint()))));
    expect(terminal(events)).toMatchObject({ type: "error", error: { code: "not-initialized" } });
  });
});

describe("importModel", () => {
  it("downloads a missing default source after confirmation and produces a configuration", async () => {
    const { host, app } = await initialized();
    const events = await drive(host, host.importModel(handle(fakeFile("tiny.safetensors", stubCheckpoint()))), accept(host));
    const [confirm] = requests(events);
    expect(confirm).toMatchObject({
      kind: "confirm-download",
      source: { repo: "stub/vocab" },
      files: [{ path: "vocab.json", bytes: 11 }],
      totalBytes: 11,
      destination: { type: "app", path: "downloads/models/stub/vocab" },
    });
    expect(events.some((e) => e.type === "progress" && e.stage === "download")).toBe(true);
    const r = result(events);
    expect(r.complete).toBe(true);
    expect(r.configuration).toMatchObject({
      name: "tiny",
      pipeline: "stub",
      components: {
        net: { scheme: "stub-file", location: { type: "import", path: "" } },
        vocab: { scheme: "vocab-json", location: { type: "app", path: "downloads/models/stub/vocab" } },
      },
    });
    expect(await readFake(app, "downloads/models/stub/vocab/vocab.json")).toBe('{"hello":1}');
  });

  it("downloads a missing graph component as a subfolder and verifies it when adding", async () => {
    const files: Record<string, Uint8Array | string> = {
      "net/config.json": "{}",
      "net/model.safetensors": makeSafetensors({ "w.weight": { dtype: "F16", shape: [2, 2] } }),
      "vocab.json": "{}",
    };
    const fetchFn = (async (url: string, init?: RequestInit) => {
      const path = decodeURIComponent(String(url).split("/resolve/main/")[1]);
      const body = files[path];
      if (body === undefined) return new Response(null, { status: 404 });
      const bytes = typeof body === "string" ? new TextEncoder().encode(body) : body;
      return new Response(init?.method === "HEAD" ? null : (bytes as BodyInit), { headers: { "content-length": String(bytes.length) } });
    }) as unknown as typeof fetch;
    const { host } = await initialized({ fetch: fetchFn });
    // Detected as the stub pipeline, but holds no `net` tensors.
    const checkpoint = fakeFile("other.safetensors", makeSafetensors({ "stub.other.weight": { dtype: "F16", shape: [1] } }));
    const events = await drive(host, host.importModel(handle(checkpoint)), accept(host));
    expect(requests(events).filter((r) => r.kind === "confirm-download").map((r) => (r as { source: { repo: string } }).source.repo)).toEqual([
      "stub/net",
      "stub/vocab",
    ]);
    const r = result(events);
    expect(r.configuration!.components.net).toEqual({
      scheme: "stub-folder",
      location: { type: "app", path: "downloads/models/stub/net/net" },
    });
    expect(await host.addModel(r.configuration!)).toMatchObject({ availability: "available" });
  });

  it("makes no network request when the download already exists", async () => {
    const fetchFn = vi.fn();
    const { host } = await initialized({
      fetch: fetchFn as unknown as typeof fetch,
      app: fakeDirectory("genai", { downloads: { models: { stub: { vocab: { "vocab.json": "{}" } } } } }),
    });
    const events = await drive(host, host.importModel(handle(fakeFile("tiny.safetensors", stubCheckpoint()))));
    expect(requests(events)).toEqual([]);
    expect(result(events).complete).toBe(true);
    expect(fetchFn).not.toHaveBeenCalled();
  });

  it("asks for files when the download is declined; declining again leaves the component missing", async () => {
    const { host } = await initialized();
    const events = await drive(host, host.importModel(handle(fakeFile("tiny.safetensors", stubCheckpoint()))));
    expect(requests(events).map((r) => r.kind)).toEqual(["confirm-download", "select-files"]);
    expect(requests(events)[1]).toMatchObject({ component: { id: "vocab" }, directory: true });
    const r = result(events);
    expect(r.complete).toBe(false);
    expect(r.configuration).toBeUndefined();
    expect(r.components.find((c) => c.id === "vocab")).toMatchObject({ status: "missing", sources: [{ source: { repo: "stub/vocab" } }] });
  });

  it("uses a picked folder for a declined download", async () => {
    const { host } = await initialized();
    const picked = fakeDirectory("my-vocab", { "vocab.json": "{}" });
    const events = await drive(host, host.importModel(handle(fakeFile("tiny.safetensors", stubCheckpoint()))), (r) =>
      r.kind === "select-files" ? { kind: "select-files", source: handle(picked) } : { kind: "declined" },
    );
    const r = result(events);
    expect(r.complete).toBe(true);
    expect(r.configuration!.components.vocab).toMatchObject({ scheme: "vocab-json", location: { type: "import", path: "" } });
  });

  it("asks which pipeline when several match, and fails with no-match when none do", async () => {
    const { host } = await initialized({ pipelines: [stubPipeline("a"), stubPipeline("b")] });
    const events = await drive(host, host.importModel(handle(fakeFile("tiny.safetensors", stubCheckpoint()))), (r) =>
      r.kind === "choose" ? { kind: "choose", id: "b" } : { kind: "declined" },
    );
    expect(requests(events)[0]).toMatchObject({ kind: "choose", options: [{ id: "a" }, { id: "b" }] });
    expect(result(events).pipeline.id).toBe("b");

    const none = await drive(host, host.importModel(handle(fakeFile("other.safetensors", makeSafetensors({ "x.w": { dtype: "F16", shape: [1] } })))));
    expect(terminal(none)).toMatchObject({ type: "error", error: { code: "no-match" } });
  });

  it("fails with download-failed and leaves no file when the download fails", async () => {
    const { host, app } = await initialized({ fetch: (async () => new Response(null, { status: 500 })) as unknown as typeof fetch });
    const events = await drive(host, host.importModel(handle(fakeFile("tiny.safetensors", stubCheckpoint()))), accept(host));
    expect(terminal(events)).toMatchObject({ type: "error", error: { code: "download-failed" } });
    expect(await readFake(app, "downloads/models/stub/vocab/vocab.json")).toBeUndefined();
  });
});

describe("locateComponent", () => {
  it("checks one picked source against one component", async () => {
    const { host } = await initialized();
    const located = await host.locateComponent({ pipelineId: "stub", componentId: "net", source: handle(fakeFile("n.safetensors", stubCheckpoint())) });
    expect(located).toMatchObject({ status: "located", location: { scheme: "stub-file" } });
    const wrong = await host.locateComponent({
      pipelineId: "stub",
      componentId: "net",
      source: handle(fakeFile("n.safetensors", makeSafetensors({ "stub.net.w.weight": { dtype: "F16", shape: [3] } }))),
    });
    expect(wrong).toMatchObject({ status: "mismatch", mismatched: [{ name: "w.weight" }] });
    await expect(host.locateComponent({ pipelineId: "stub", componentId: "nope", source: handle(fakeFile("x", "")) })).rejects.toMatchObject({
      code: "unknown-model",
    });
  });
});

describe("model list", () => {
  async function imported() {
    const made = await initialized();
    const checkpoint = fakeFile("tiny.safetensors", stubCheckpoint());
    const events = await drive(made.host, made.host.importModel(handle(checkpoint)), accept(made.host));
    return { ...made, checkpoint, configuration: result(events).configuration! };
  }

  it("adds a model as models/<id>.json and lists it as available", async () => {
    const { host, app, configuration } = await imported();
    const entry = await host.addModel(configuration);
    expect(entry).toMatchObject({ id: "tiny", availability: "available", pipeline: { id: "stub" }, loaded: false });
    expect(JSON.parse((await readFake(app, "models/tiny.json"))!)).toEqual({ version: 1, ...configuration });
    expect((await host.listModels()).map((e) => e.id)).toEqual(["tiny"]);
  });

  it("rejects incomplete or mismatched configurations", async () => {
    const { host, configuration } = await imported();
    const { vocab: _, ...rest } = configuration.components;
    await expect(host.addModel({ ...configuration, components: rest })).rejects.toMatchObject({ code: "incomplete" });
    await expect(
      host.addModel({ ...configuration, components: { ...configuration.components, net: { ...configuration.components.net, scheme: "nope" } } }),
    ).rejects.toMatchObject({ code: "mismatch" });
  });

  it("reports needs-permission, missing-files and invalid entries", async () => {
    const { host, app, checkpoint, configuration } = await imported();
    await host.addModel(configuration);
    (checkpoint as unknown as { permission: PermissionState }).permission = "prompt";
    expect((await host.listModels())[0].availability).toBe("needs-permission");
    (checkpoint as unknown as { permission: PermissionState; deleted: boolean }).permission = "granted";
    (checkpoint as unknown as { deleted: boolean }).deleted = true;
    expect((await host.listModels())[0]).toMatchObject({ availability: "missing-files", missingFiles: [{ type: "import" }] });

    const models = await app.getDirectoryHandle("models");
    const broken = await models.getFileHandle("broken.json", { create: true });
    const w = await broken.createWritable();
    await w.write("{");
    await w.close();
    expect((await host.listModels()).find((e) => e.id === "broken")).toMatchObject({ availability: "invalid", reason: expect.any(String) });
  });

  it("removes only the configuration and forgets imports no model references", async () => {
    const { host, app, handles, configuration } = await imported();
    await host.addModel(configuration);
    const importKeys = async () => (await handles.keys()).filter((k) => k.startsWith("import:"));
    expect(await importKeys()).toHaveLength(1);
    await host.removeModel("tiny");
    expect(await host.listModels()).toEqual([]);
    expect(await readFake(app, "downloads/models/stub/vocab/vocab.json")).toBeDefined();
    // Imported this session: kept until the next initialize.
    expect(await importKeys()).toHaveLength(1);
    const { host: next } = makeHost({ handles, app });
    await drive(next, next.initialize());
    expect(await importKeys()).toHaveLength(0);
  });

  it("persists across host instances and reuses the import id for the same file", async () => {
    const { host, app, handles, checkpoint, configuration } = await imported();
    await host.addModel(configuration);
    const { host: next } = makeHost({ handles, app });
    await drive(next, next.initialize());
    const [entry] = await next.listModels();
    expect(entry).toMatchObject({ id: "tiny", availability: "available" });
    const again = await drive(next, next.importModel(handle(checkpoint)));
    expect(result(again).source).toEqual(configuration.components.net.location);
  });

  it("registers picks inside the app directory as app locations", async () => {
    const app = fakeDirectory("genai", { models: {}, mine: { "tiny.safetensors": stubCheckpoint() } });
    const { host } = await initialized({ app });
    const inside = await (await app.getDirectoryHandle("mine")).getFileHandle("tiny.safetensors");
    const events = await drive(host, host.importModel(handle(inside)), accept(host));
    expect(result(events).source).toEqual({ type: "app", path: "mine/tiny.safetensors" });
  });
});
