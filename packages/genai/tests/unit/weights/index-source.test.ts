import { indexComponentRoot, indexSource } from "../../../src/webnn/core/weights/readers";
import { memoryStore, Roots } from "../../../src/webnn/roots";
import { fakeDirectory, fakeFile, makeSafetensors } from "../../helpers/fs-handles";

async function rootOf(handle: FileSystemFileHandle | FileSystemDirectoryHandle) {
  const roots = new Roots(memoryStore());
  return (await roots.rootFor(await roots.register(handle)))!;
}

const weights = makeSafetensors({ "a.weight": { dtype: "F16", shape: [2] } });

describe("indexSource", () => {
  it("indexes a file with the reader for its extension", async () => {
    const index = await indexSource(await rootOf(fakeFile("m.safetensors", weights)), "image");
    expect(index.entries).toMatchObject([{ name: "a.weight", location: { type: "import", path: "" } }]);
    expect(index.location).toMatchObject({ type: "import", path: "" });
  });

  it("rejects files without a reader", async () => {
    await expect(indexSource(await rootOf(fakeFile("m.ckpt", "x")), "image")).rejects.toMatchObject({ code: "no-reader" });
  });

  it("rejects folders no folder reader recognises (folders are never scanned)", async () => {
    const dir = fakeDirectory("models", { "m.safetensors": weights });
    await expect(indexSource(await rootOf(dir), "image")).rejects.toMatchObject({ code: "no-reader" });
  });

  it("surfaces corrupt files", async () => {
    await expect(indexSource(await rootOf(fakeFile("m.safetensors", "garbage!")), "image")).rejects.toMatchObject({
      code: "corrupt-file",
    });
  });
});

describe("indexComponentRoot", () => {
  it("indexes a folder's direct model files, preferring fp16 duplicates, with the given group", async () => {
    const dir = fakeDirectory("unet", {
      "diffusion_pytorch_model.safetensors": weights,
      "diffusion_pytorch_model.fp16.safetensors": weights,
      "config.json": "{}",
      nested: { "x.safetensors": weights },
    });
    const index = await indexComponentRoot(await rootOf(dir), "image", { group: "unet" });
    expect(index.entries).toHaveLength(1);
    expect(index.entries[0]).toMatchObject({ group: "unet", location: { path: "diffusion_pytorch_model.fp16.safetensors" } });
    expect(index.files).toEqual([
      "config.json",
      "diffusion_pytorch_model.fp16.safetensors",
      "diffusion_pytorch_model.safetensors",
      "nested/x.safetensors",
    ]);
    expect(await (await index.readFile("config.json"))?.text()).toBe("{}");
  });

  it("lists a non-model file as the only file for file components", async () => {
    const index = await indexComponentRoot(await rootOf(fakeFile("tokenizer.json", "{}")), "image");
    expect(index.entries).toEqual([]);
    expect(index.files).toEqual(["tokenizer.json"]);
  });
});
