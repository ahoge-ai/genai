import type { ImportEvent } from "../../../src/protocol";
import { sd15 } from "../../../src/webnn/image/pipelines/sd15";
import { fakeDirectory, fakeFile, makeSafetensors } from "../../helpers/fs-handles";
import { drive, initialized, requests, terminal } from "../../helpers/host";

// Header-only checkpoints: importing never reads tensor data, so a few key tensors suffice.
const ldm = (convInChannels: number, crossDim: number) =>
  makeSafetensors({
    "model.diffusion_model.input_blocks.0.0.weight": { dtype: "F16", shape: [320, convInChannels, 3, 3] },
    "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight": { dtype: "F16", shape: [320, crossDim] },
  });

const source = (name: string, data: Uint8Array) => ({ kind: "handle" as const, handle: fakeFile(name, data) });
const noNetwork = (async () => {
  throw new Error("no network in this test");
}) as unknown as typeof fetch;

async function importFile(name: string, data: Uint8Array) {
  const { host } = await initialized({ pipelines: [sd15], fetch: noNetwork });
  return drive(host, host.importModel(source(name, data)));
}

const done = (events: ImportEvent[]) => {
  const last = terminal(events);
  if (last.type !== "done") throw new Error(JSON.stringify(last));
  return last.result;
};

describe("SD1.5 import", () => {
  it("identifies an SD1.x checkpoint and reports per-component status", async () => {
    const events = await importFile("dreamshaper.safetensors", ldm(4, 768));
    const result = done(events);
    expect(result.pipeline.id).toBe("sd15");
    expect(result.suggestedName).toBe("dreamshaper");
    expect(result.complete).toBe(false);
    const byId = Object.fromEntries(result.components.map((c) => [c.id, c.status]));
    expect(byId).toEqual({ text_encoder: "missing", unet: "mismatch", vae_decoder: "missing", tokenizer: "missing" });
    // Components with default sources are offered per repo before anything is downloaded.
    expect(requests(events).filter((r) => r.kind === "confirm-download")).toMatchObject([
      {
        source: { repo: "stable-diffusion-v1-5/stable-diffusion-v1-5" },
        files: [
          { path: "text_encoder/config.json" },
          { path: "text_encoder/model.fp16.safetensors" },
          { path: "vae/config.json" },
          { path: "vae/diffusion_pytorch_model.fp16.safetensors" },
        ],
        destination: { type: "app", path: "downloads/models/stable-diffusion-v1-5/stable-diffusion-v1-5" },
      },
      { source: { repo: "openai/clip-vit-large-patch14" }, files: [{ path: "vocab.json" }, { path: "merges.txt" }] },
    ]);
  });

  it("rejects SD2-style 1024-wide cross-attention", async () => {
    expect(terminal(await importFile("sd2.safetensors", ldm(4, 1024)))).toMatchObject({ type: "error", error: { code: "no-match" } });
  });

  it("names the unsupported inpainting variant without asking for anything", async () => {
    const events = await importFile("inpaint.safetensors", ldm(9, 768));
    expect(done(events).variant).toMatchObject({ id: "inpainting", supported: false });
    expect(done(events).complete).toBe(false);
    expect(requests(events)).toEqual([]);
  });

  it("rejects files with no reader", async () => {
    expect(terminal(await importFile("model.ckpt", new Uint8Array(16)))).toMatchObject({ type: "error", error: { code: "no-reader" } });
  });
});

describe("SD1.5 import (diffusers folders)", () => {
  const folder = (className: string, unetConfig: Record<string, unknown>) =>
    fakeDirectory("sd-folder", {
      "model_index.json": JSON.stringify({ _class_name: className }),
      unet: {
        "config.json": JSON.stringify(unetConfig),
        "diffusion_pytorch_model.fp16.safetensors": makeSafetensors({ "conv_in.weight": { dtype: "F16", shape: [320, 4, 3, 3] } }),
      },
      tokenizer: { "vocab.json": "{}", "merges.txt": "" },
    });

  async function importFolder(dir: FileSystemDirectoryHandle) {
    const { host } = await initialized({ pipelines: [sd15], fetch: noNetwork });
    return drive(host, host.importModel({ kind: "handle", handle: dir }));
  }

  it("detects SD1.5 from unet/config.json and reads components from their subfolders", async () => {
    const result = done(await importFolder(folder("StableDiffusionPipeline", { in_channels: 4, cross_attention_dim: 768 })));
    expect(result.pipeline.id).toBe("sd15");
    expect(result.variant).toBeUndefined();
    const unet = result.components.find((c) => c.id === "unet");
    expect(unet).toMatchObject({ status: "mismatch", location: { scheme: "diffusers", location: { type: "import", path: "unet" } } });
    // The folder's own tokenizer files are found (here they do not parse as CLIP).
    expect(result.components.find((c) => c.id === "tokenizer")).toMatchObject({
      status: "mismatch",
      location: { scheme: "vocab-merges", location: { path: "tokenizer" } },
    });
  });

  it("rejects SD2 folders, which share the class name", async () => {
    const events = await importFolder(folder("StableDiffusionPipeline", { in_channels: 4, cross_attention_dim: 1024 }));
    expect(terminal(events)).toMatchObject({ type: "error", error: { code: "no-match" } });
  });

  it("rejects other pipeline classes", async () => {
    const events = await importFolder(folder("StableDiffusionXLPipeline", { in_channels: 4, cross_attention_dim: 768 }));
    expect(terminal(events)).toMatchObject({ type: "error", error: { code: "no-match" } });
  });

  it.each([
    [9, "inpainting"],
    [8, "instruct-pix2pix"],
  ])("names %i-channel UNets as the unsupported %s variant", async (channels, variant) => {
    const result = done(await importFolder(folder("StableDiffusionPipeline", { in_channels: channels, cross_attention_dim: 768 })));
    expect(result.variant).toMatchObject({ id: variant, supported: false });
  });
});
