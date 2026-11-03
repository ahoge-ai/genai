import { resolveCoverage } from "../../../src/webnn/core/weights/coverage";
import type { SourceIndex } from "../../../src/webnn/core/weights/readers";
import { ldmUnetToDiffusers, ldmVaeToDiffusers } from "../../../src/webnn/image/pipelines/sd15/mapping";
import { textEncoder } from "../../../src/webnn/image/pipelines/sd15/text-encoder";
import { unet } from "../../../src/webnn/image/pipelines/sd15/unet";
import { vaeDecoder } from "../../../src/webnn/image/pipelines/sd15/vae";

// Key lists generated from the original LDM (CompVis) module layout, independent of the diffusers walk.
const wb = (p: string) => [`${p}.weight`, `${p}.bias`];
const ldmResnet = (p: string, shortcut: boolean) => [
  ...["in_layers.0", "in_layers.2", "emb_layers.1", "out_layers.0", "out_layers.3"].flatMap((m) => wb(`${p}.${m}`)),
  ...(shortcut ? wb(`${p}.skip_connection`) : []),
];
const ldmAttention = (p: string) => {
  const t = `${p}.transformer_blocks.0`;
  return [
    ...wb(`${p}.norm`),
    ...wb(`${p}.proj_in`),
    ...["attn1", "attn2"].flatMap((a) => [
      `${t}.${a}.to_q.weight`,
      `${t}.${a}.to_k.weight`,
      `${t}.${a}.to_v.weight`,
      ...wb(`${t}.${a}.to_out.0`),
    ]),
    ...["norm1", "norm2", "norm3", "ff.net.0.proj", "ff.net.2"].flatMap((m) => wb(`${t}.${m}`)),
    ...wb(`${p}.proj_out`),
  ];
};

function ldmUnetKeys(): string[] {
  const keys = [...wb("time_embed.0"), ...wb("time_embed.2"), ...wb("input_blocks.0.0"), ...wb("out.0"), ...wb("out.2")];
  for (let n = 1; n <= 11; n++) {
    if (n % 3 === 0) {
      keys.push(...wb(`input_blocks.${n}.0.op`));
      continue;
    }
    keys.push(...ldmResnet(`input_blocks.${n}.0`, n === 4 || n === 7));
    if (n < 10) keys.push(...ldmAttention(`input_blocks.${n}.1`));
  }
  keys.push(...ldmResnet("middle_block.0", false), ...ldmAttention("middle_block.1"), ...ldmResnet("middle_block.2", false));
  for (let n = 0; n <= 11; n++) {
    keys.push(...ldmResnet(`output_blocks.${n}.0`, true));
    if (n >= 3) keys.push(...ldmAttention(`output_blocks.${n}.1`));
  }
  keys.push(...wb("output_blocks.2.1.conv"), ...wb("output_blocks.5.2.conv"), ...wb("output_blocks.8.2.conv"));
  return keys;
}

function ldmVaeKeys(): string[] {
  const resnet = (p: string, shortcut: boolean) => [
    ...["norm1", "conv1", "norm2", "conv2"].flatMap((m) => wb(`${p}.${m}`)),
    ...(shortcut ? wb(`${p}.nin_shortcut`) : []),
  ];
  const keys = [...wb("post_quant_conv"), ...wb("decoder.conv_in"), ...wb("decoder.norm_out"), ...wb("decoder.conv_out")];
  keys.push(...resnet("decoder.mid.block_1", false), ...resnet("decoder.mid.block_2", false));
  keys.push(...["norm", "q", "k", "v", "proj_out"].flatMap((m) => wb(`decoder.mid.attn_1.${m}`)));
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 3; j++) keys.push(...resnet(`decoder.up.${i}.block.${j}`, j === 0 && (i === 0 || i === 1)));
    if (i > 0) keys.push(...wb(`decoder.up.${i}.upsample.conv`));
  }
  return keys;
}

function expectBijection(ldm: string[], map: (k: string) => string | null, manifest: Record<string, unknown>) {
  const mapped = ldm.map((k) => [k, map(k)] as const);
  const unmapped = mapped.filter(([, v]) => v === null).map(([k]) => k);
  expect(unmapped).toEqual([]);
  const names = new Set(mapped.map(([, v]) => v!));
  expect(names.size).toBe(ldm.length);
  expect([...names].filter((n) => !(n in manifest))).toEqual([]);
  expect(Object.keys(manifest).filter((n) => !names.has(n))).toEqual([]);
}

describe("SD1.5 manifests", () => {
  it("have the known diffusers tensor counts", () => {
    expect(Object.keys(unet.weights)).toHaveLength(686);
    expect(Object.keys(textEncoder.weights)).toHaveLength(196);
    expect(Object.keys(vaeDecoder.weights)).toHaveLength(140);
  });

  it("UNet shapes follow the channel plan", () => {
    expect(unet.weights["conv_in.weight"].shape).toEqual([320, 4, 3, 3]);
    expect(unet.weights["up_blocks.0.resnets.0.conv1.weight"].shape).toEqual([1280, 2560, 3, 3]);
    expect(unet.weights["up_blocks.3.resnets.0.conv_shortcut.weight"].shape).toEqual([320, 960, 1, 1]);
    expect(unet.weights["down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight"].shape).toEqual([320, 768]);
    expect(unet.weights["mid_block.attentions.0.transformer_blocks.0.ff.net.0.proj.weight"].shape).toEqual([10240, 1280]);
  });
});

describe("LDM single-file mapping", () => {
  it("maps every LDM UNet key one-to-one onto the manifest", () => {
    expectBijection(ldmUnetKeys(), ldmUnetToDiffusers, unet.weights);
  });

  it("maps every LDM VAE decoder key one-to-one onto the manifest", () => {
    expectBijection(ldmVaeKeys(), ldmVaeToDiffusers, vaeDecoder.weights);
  });

  it("ignores encoder-side VAE keys", () => {
    expect(ldmVaeToDiffusers("encoder.conv_in.weight")).toBeNull();
    expect(ldmVaeToDiffusers("quant_conv.weight")).toBeNull();
  });
});

describe("standalone VAE files", () => {
  // Header-only index: coverage reads names and shapes, never data.
  const indexOf = (tensors: [string, number[]][]): SourceIndex => {
    const location = { type: "import" as const, id: "vae", path: "" };
    return {
      location,
      entries: tensors.map(([name, shape]) => ({
        name,
        shape,
        dataType: "float16",
        offset: 0,
        length: 0,
        source: { name: "vae.safetensors", size: 0, read: async () => new Uint8Array() },
        location,
      })),
      folders: [],
      files: ["vae.safetensors"],
      readFile: async () => undefined,
      locate: () => location,
    };
  };
  const manifestShape = (canonical: string) => [...vaeDecoder.weights[canonical].shape];
  const attn = (canonical: string) => /attentions\.0\.to_(q|k|v|out\.0)\.weight$/.test(canonical);

  it("locates an LDM-format VAE file (no checkpoint prefix, encoder keys ignored)", async () => {
    const ldm = ldmVaeKeys().map((k): [string, number[]] => {
      const canonical = ldmVaeToDiffusers(k)!;
      const shape = manifestShape(canonical);
      return [k, attn(canonical) ? [...shape, 1, 1] : shape];
    });
    const index = indexOf([...ldm, ["encoder.conv_in.weight", [128, 3, 3, 3]], ["quant_conv.weight", [8, 8, 1, 1]]]);
    expect((await resolveCoverage(vaeDecoder, index)).status).toMatchObject({ status: "located", location: { scheme: "ldm-vae-file" } });
  });

  it("locates a diffusers-format VAE file outside its folder, including legacy attention names", async () => {
    const tensors = Object.keys(vaeDecoder.weights).map((k): [string, number[]] => [
      k.replace(".to_q.", ".query."),
      manifestShape(k),
    ]);
    expect((await resolveCoverage(vaeDecoder, indexOf(tensors))).status).toMatchObject({
      status: "located",
      location: { scheme: "diffusers-vae-file" },
    });
  });
});
