import { indexSource } from "../../../src/webnn/core/weights/readers";
import { diffusersReader, preferFp16 } from "../../../src/webnn/core/weights/readers/diffusers";
import { memoryStore, Roots } from "../../../src/webnn/roots";
import { fakeDirectory, makeSafetensors } from "../../helpers/fs-handles";

async function rootOf(dir: FileSystemDirectoryHandle) {
  const roots = new Roots(memoryStore());
  return (await roots.rootFor(await roots.register(dir)))!;
}

const weights = (name: string) => makeSafetensors({ [name]: { dtype: "F16", shape: [2] } });

const sdFolder = () =>
  fakeDirectory("sd15", {
    "model_index.json": JSON.stringify({ _class_name: "StableDiffusionPipeline", unet: ["diffusers", "UNet2DConditionModel"] }),
    unet: {
      "config.json": JSON.stringify({ in_channels: 4, cross_attention_dim: 768 }),
      "diffusion_pytorch_model.safetensors": weights("full.weight"),
      "diffusion_pytorch_model.fp16.safetensors": weights("half.weight"),
    },
    vae: { "config.json": "{}", "diffusion_pytorch_model.safetensors": weights("vae.weight") },
    tokenizer: { "vocab.json": "{}", "merges.txt": "" },
    scheduler: { "scheduler_config.json": "{}" },
  });

describe("diffusers folder reader", () => {
  it("recognises folders with model_index.json", async () => {
    expect(await diffusersReader.recognises(sdFolder())).toBe(true);
    expect(await diffusersReader.recognises(fakeDirectory("x", { "a.safetensors": "" }))).toBe(false);
  });

  it("reads the class name, per-subfolder configs and headers, preferring fp16 files", async () => {
    const index = await indexSource(await rootOf(sdFolder()), "image");
    expect(index.folders).toHaveLength(1);
    const [folder] = index.folders;
    expect(folder.className).toBe("StableDiffusionPipeline");
    expect(folder.groups.map((g) => g.path)).toEqual(["unet", "vae"]);
    expect(folder.groups[0].config).toEqual({ in_channels: 4, cross_attention_dim: 768 });
    expect(index.entries.map((e) => [e.group, e.name, e.location.path])).toEqual([
      ["unet", "half.weight", "unet/diffusion_pytorch_model.fp16.safetensors"],
      ["vae", "vae.weight", "vae/diffusion_pytorch_model.safetensors"],
    ]);
    expect(index.files).toContain("tokenizer/vocab.json");
    expect(await (await index.readFile("tokenizer/vocab.json"))?.text()).toBe("{}");
  });

  it("reports an unreadable model_index.json as corrupt", async () => {
    const dir = fakeDirectory("bad", { "model_index.json": "{" });
    await expect(indexSource(await rootOf(dir), "image")).rejects.toMatchObject({ code: "corrupt-file" });
  });

  it("still rejects folders without model_index.json", async () => {
    const dir = fakeDirectory("loose", { unet: { "diffusion_pytorch_model.safetensors": weights("a") } });
    await expect(indexSource(await rootOf(dir), "image")).rejects.toMatchObject({ code: "no-reader" });
  });

  it("prefers fp16 duplicates", () => {
    expect(preferFp16(["model.safetensors", "model.fp16.safetensors", "other.safetensors"])).toEqual([
      "model.fp16.safetensors",
      "other.safetensors",
    ]);
  });
});
