import type { ImportEvent } from "../../../src/protocol";
import { sd15 } from "../../../src/webnn/image/pipelines/sd15";
import { fakeFile, makeSafetensors } from "../../helpers/fs-handles";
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
    // Tokenizer has a default source: the host asks before downloading it.
    expect(requests(events)[0]).toMatchObject({
      kind: "confirm-download",
      source: { repo: "openai/clip-vit-large-patch14" },
      files: [{ path: "vocab.json" }, { path: "merges.txt" }],
    });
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
