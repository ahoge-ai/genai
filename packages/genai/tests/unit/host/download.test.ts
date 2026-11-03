import { appDownloads, downloadFiles, fileUrl, lookupSizes } from "../../../src/webnn/download";
import { fakeDirectory, makeSafetensors, readFake } from "../../helpers/fs-handles";

const source = { type: "hf" as const, repo: "openai/clip-vit-large-patch14" };

function body(chunks: (string | Error)[]): ReadableStream<Uint8Array> {
  let i = 0;
  return new ReadableStream({
    pull(controller) {
      const next = chunks[i++];
      if (next === undefined) controller.close();
      else if (next instanceof Error) controller.error(next);
      else controller.enqueue(new TextEncoder().encode(next));
    },
  });
}

function mockFetch(files: Record<string, (string | Error)[] | number>) {
  const calls: { url: string; method: string }[] = [];
  const fn = (async (url: string, init?: RequestInit) => {
    const method = init?.method ?? "GET";
    calls.push({ url, method });
    const path = decodeURIComponent(url.split("/resolve/main/")[1]);
    const file = files[path];
    if (typeof file === "number") return new Response(null, { status: file });
    if (!file) return new Response(null, { status: 404 });
    const size = file.filter((c) => typeof c === "string").join("").length;
    if (method === "HEAD") return new Response(null, { headers: { "content-length": String(size) } });
    return new Response(body(file), { headers: { "content-length": String(size) } });
  }) as unknown as typeof fetch;
  return { fn, calls };
}

describe("HF downloads", () => {
  it("builds resolve URLs", () => {
    expect(fileUrl(source, "vocab.json")).toBe("https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/vocab.json");
    expect(fileUrl({ ...source, revision: "abc" }, "a b/c.json")).toBe(
      "https://huggingface.co/openai/clip-vit-large-patch14/resolve/abc/a%20b/c.json",
    );
  });

  it("looks up sizes with HEAD requests", async () => {
    const { fn, calls } = mockFetch({ "vocab.json": ["12345"], "merges.txt": ["12"] });
    expect(await lookupSizes(source, ["vocab.json", "merges.txt", "gone.txt"], fn)).toEqual([
      { path: "vocab.json", bytes: 5 },
      { path: "merges.txt", bytes: 2 },
      { path: "gone.txt" },
    ]);
    expect(calls.every((c) => c.method === "HEAD")).toBe(true);
  });

  it("streams files into downloads/models/<org>/<repo>/ with progress", async () => {
    const app = fakeDirectory("genai");
    const { fn } = mockFetch({ "vocab.json": ['{"a":', "1}"], "sub/merges.txt": ["x y"] });
    const progress: unknown[] = [];
    await downloadFiles(app, source, [{ path: "vocab.json" }, { path: "sub/merges.txt" }], {
      fetch: fn,
      onProgress: (p) => progress.push(p),
    });
    expect(await readFake(app, "downloads/models/openai/clip-vit-large-patch14/vocab.json")).toBe('{"a":1}');
    expect(await readFake(app, "downloads/models/openai/clip-vit-large-patch14/sub/merges.txt")).toBe("x y");
    expect(progress).toContainEqual({ path: "vocab.json", bytes: 7, totalBytes: 7 });
    expect(await appDownloads(app).has(source, ["vocab.json", "sub/merges.txt"])).toBe(true);
    expect(await appDownloads(app).has(source, ["tokenizer.json"])).toBe(false);
  });

  it("leaves no partial file when a download fails", async () => {
    const app = fakeDirectory("genai");
    const { fn } = mockFetch({ "vocab.json": ["{", new Error("connection reset")] });
    await expect(downloadFiles(app, source, [{ path: "vocab.json" }], { fetch: fn })).rejects.toMatchObject({
      code: "download-failed",
    });
    expect(await appDownloads(app).has(source, ["vocab.json"])).toBe(false);
  });

  it("fails with download-failed on HTTP errors", async () => {
    const { fn } = mockFetch({ "vocab.json": 503 });
    await expect(downloadFiles(fakeDirectory("genai"), source, [{ path: "vocab.json" }], { fetch: fn })).rejects.toMatchObject({
      code: "download-failed",
      details: { status: 503 },
    });
  });

  it("leaves no partial file when cancelled", async () => {
    const app = fakeDirectory("genai");
    const controller = new AbortController();
    const { fn } = mockFetch({ "vocab.json": ["{", "}"] });
    const run = downloadFiles(app, source, [{ path: "vocab.json" }], {
      fetch: fn,
      signal: controller.signal,
      onProgress: () => controller.abort(new Error("cancelled")),
    });
    await expect(run).rejects.toMatchObject({ code: "aborted" });
    expect(await appDownloads(app).has(source, ["vocab.json"])).toBe(false);
  });

  it("indexes downloaded files grouped by subfolder without model_index.json", async () => {
    const sd = { type: "hf" as const, repo: "org/sd" };
    const app = fakeDirectory("genai", {
      downloads: {
        models: {
          org: {
            sd: {
              unet: {
                "config.json": JSON.stringify({ in_channels: 4 }),
                "model.safetensors": makeSafetensors({ "conv_in.weight": { dtype: "F16", shape: [320, 4, 3, 3] } }),
              },
            },
          },
        },
      },
    });
    const index = await appDownloads(app).index(sd, ["unet/config.json", "unet/model.safetensors"]);
    expect(index.entries).toMatchObject([
      { name: "conv_in.weight", group: "unet", location: { type: "app", path: "downloads/models/org/sd/unet/model.safetensors" } },
    ]);
    expect(index.folders[0].groups).toMatchObject([{ path: "unet", config: { in_channels: 4 } }]);
    expect(index.files).toEqual(["unet/config.json", "unet/model.safetensors"]);
  });
});
