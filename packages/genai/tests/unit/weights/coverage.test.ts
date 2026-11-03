import { defineComponent, defineFileComponent } from "../../../src/webnn/core/component";
import { resolveCoverage } from "../../../src/webnn/core/weights/coverage";
import { prefixScheme } from "../../../src/webnn/core/weights/naming";
import { indexComponentRoot, indexSource } from "../../../src/webnn/core/weights/readers";
import { appDownloads } from "../../../src/webnn/download";
import { memoryStore, Roots } from "../../../src/webnn/roots";
import { fakeDirectory, fakeFile, makeSafetensors } from "../../helpers/fs-handles";

const vae = defineComponent({
  id: "vae",
  label: "VAE",
  inputs: () => ({}),
  outputs: () => ({}),
  weights: {
    "conv.weight": { dataType: "float32", shape: [4, 4] },
    "conv.bias": { dataType: "float32", shape: [4] },
  },
  mapping: [prefixScheme("single", "first_stage_model."), prefixScheme("bare", "")],
  sources: [
    { source: { type: "hf", repo: "org/vae" }, files: ["vae/config.json", "vae/model.safetensors"], scheme: "folder" },
  ],
  ops: [],
  shapeDependent: false,
  build: () => ({}),
});
// Same component, also readable from a downloaded diffusers-style subfolder.
const vaeWithFolder = { ...vae, mapping: [...vae.mapping, prefixScheme("folder", "", { folder: "vae" })] };

const tokenizer = defineFileComponent({
  id: "tokenizer",
  label: "Tokenizer",
  folder: "tokenizer",
  layouts: [
    { id: "pair", files: ["vocab.json", "merges.txt"] },
    { id: "single", files: ["tokenizer.json"] },
  ],
  sources: [{ source: { type: "hf", repo: "org/tok" }, files: ["vocab.json", "merges.txt"], scheme: "pair" }],
  async parse(files, layout) {
    const text = await (files["vocab.json"] ?? files["tokenizer.json"]).text();
    if (text === "bad") throw new Error("bad vocabulary");
    return { layout, text };
  },
});

const tensors = {
  ok: { "first_stage_model.conv.weight": { dtype: "F16", shape: [4, 4] }, "first_stage_model.conv.bias": { dtype: "F16", shape: [4] } },
};

async function index(handle: FileSystemFileHandle | FileSystemDirectoryHandle) {
  const roots = new Roots(memoryStore());
  const root = (await roots.rootFor(await roots.register(handle)))!;
  return { root, index: () => indexSource(root, "image"), component: () => indexComponentRoot(root, "image") };
}

describe("resolveCoverage", () => {
  it("locates a component when every tensor is present", async () => {
    const { index: idx } = await index(
      fakeFile("model.safetensors", makeSafetensors({ ...tensors.ok, "unrelated.weight": { dtype: "F16", shape: [1] } })),
    );
    const { status, tensors: found } = await resolveCoverage(vae, await idx());
    expect(status).toMatchObject({ status: "located", location: { scheme: "single", location: { type: "import", path: "" } } });
    expect(found?.size).toBe(2);
  });

  it("reports mismatches with missing and mis-shaped tensors", async () => {
    const { index: idx } = await index(
      fakeFile("m.safetensors", makeSafetensors({ "first_stage_model.conv.weight": { dtype: "F16", shape: [4, 3] } })),
    );
    expect((await resolveCoverage(vae, await idx())).status).toMatchObject({
      status: "mismatch",
      missing: ["conv.bias"],
      mismatched: [{ name: "conv.weight", expected: { shape: [4, 4] }, actual: { shape: [4, 3] } }],
    });
  });

  it("reports conflicts when two files supply the component", async () => {
    const { component } = await index(
      fakeDirectory("parts", {
        "a.safetensors": makeSafetensors({ "first_stage_model.conv.weight": { dtype: "F16", shape: [4, 4] } }),
        "b.safetensors": makeSafetensors({ "first_stage_model.conv.bias": { dtype: "F16", shape: [4] } }),
      }),
    );
    expect((await resolveCoverage(vae, await component())).status.status).toBe("conflict");
  });

  it("reports missing components with their default sources", async () => {
    const { index: idx } = await index(fakeFile("x.safetensors", makeSafetensors({ "other.weight": { dtype: "F16", shape: [1] } })));
    expect((await resolveCoverage(vae, await idx())).status).toMatchObject({
      status: "missing",
      sources: [{ source: { repo: "org/vae" }, files: ["vae/config.json", "vae/model.safetensors"] }],
    });
  });

  it("falls back to a default source already downloaded (checked by path)", async () => {
    const app = fakeDirectory("genai", {
      downloads: {
        models: {
          org: {
            vae: {
              vae: {
                "config.json": "{}",
                "model.safetensors": makeSafetensors({ "conv.weight": { dtype: "F16", shape: [4, 4] }, "conv.bias": { dtype: "F16", shape: [4] } }),
              },
            },
          },
        },
      },
    });
    const { index: idx } = await index(fakeFile("x.safetensors", makeSafetensors({ "other.weight": { dtype: "F16", shape: [1] } })));
    const { status } = await resolveCoverage(vaeWithFolder, await idx(), { downloads: appDownloads(app) });
    expect(status).toMatchObject({
      status: "located",
      location: { scheme: "folder", location: { type: "app", path: "downloads/models/org/vae/vae" } },
    });
  });

  it("verifies only the configured scheme", async () => {
    const { index: idx } = await index(fakeFile("model.safetensors", makeSafetensors(tensors.ok)));
    expect((await resolveCoverage(vae, await idx(), { scheme: "bare" })).status.status).toBe("missing");
  });
});

describe("resolveCoverage (file components)", () => {
  it("locates the first complete layout and parses it", async () => {
    const { component } = await index(fakeDirectory("tok", { "tokenizer.json": "{}" }));
    const { status, value } = await resolveCoverage(tokenizer, await component());
    expect(status).toMatchObject({ status: "located", location: { scheme: "single", location: { type: "import", path: "" } } });
    expect(value).toEqual({ layout: "single", text: "{}" });
  });

  it("accepts a picked tokenizer.json file", async () => {
    const { component } = await index(fakeFile("tokenizer.json", "{}"));
    expect((await resolveCoverage(tokenizer, await component(), { folder: "" })).status.status).toBe("located");
  });

  it("reports a parse failure as mismatch with a reason", async () => {
    const { component } = await index(fakeDirectory("tok", { "vocab.json": "bad", "merges.txt": "" }));
    expect((await resolveCoverage(tokenizer, await component())).status).toMatchObject({
      status: "mismatch",
      reason: expect.stringContaining("bad vocabulary"),
    });
  });

  it("reports an incomplete layout as mismatch", async () => {
    const { component } = await index(fakeDirectory("tok", { "vocab.json": "{}" }));
    expect((await resolveCoverage(tokenizer, await component())).status).toMatchObject({
      status: "mismatch",
      missing: ["merges.txt"],
    });
  });

  it("falls back to downloaded files at the repo root", async () => {
    const app = fakeDirectory("genai", { downloads: { models: { org: { tok: { "vocab.json": "{}", "merges.txt": "a b" } } } } });
    const { index: idx } = await index(fakeFile("x.safetensors", makeSafetensors({ "other.weight": { dtype: "F16", shape: [1] } })));
    expect((await resolveCoverage(tokenizer, await idx(), { downloads: appDownloads(app) })).status).toMatchObject({
      status: "located",
      location: { scheme: "pair", location: { type: "app", path: "downloads/models/org/tok" } },
    });
  });
});
