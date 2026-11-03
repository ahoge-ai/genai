// Naming schemes: single-file (LDM / original CompVis) and diffusers-folder tensor names → the
// diffusers module names the graphs use.

import type { NameScheme } from "../../../core/weights/naming";
import type { TensorEntry } from "../../../core/weights/readers";

const LDM_UNET = "model.diffusion_model.";
const LDM_VAE = "first_stage_model.";
const LDM_TEXT = "cond_stage_model.transformer.text_model.";

function scheme(id: string, prefix: string, rename: (rest: string) => string | null, extra: Partial<NameScheme> = {}): NameScheme {
  return {
    id,
    match: (name) => (name.startsWith(prefix) ? rename(name.slice(prefix.length)) : null),
    ...extra,
  };
}

function resnetRename(rest: string): string {
  return rest
    .replace(/^in_layers\.0\./, "norm1.")
    .replace(/^in_layers\.2\./, "conv1.")
    .replace(/^emb_layers\.1\./, "time_emb_proj.")
    .replace(/^out_layers\.0\./, "norm2.")
    .replace(/^out_layers\.3\./, "conv2.")
    .replace(/^skip_connection\./, "conv_shortcut.")
    .replace(/^nin_shortcut\./, "conv_shortcut.");
}

/** LDM UNet key (without prefix) → diffusers key. */
export function ldmUnetToDiffusers(key: string): string | null {
  const fixed: [string, string][] = [
    ["time_embed.0.", "time_embedding.linear_1."],
    ["time_embed.2.", "time_embedding.linear_2."],
    ["input_blocks.0.0.", "conv_in."],
    ["out.0.", "conv_norm_out."],
    ["out.2.", "conv_out."],
  ];
  for (const [from, to] of fixed) if (key.startsWith(from)) return to + key.slice(from.length);

  let m = /^input_blocks\.(\d+)\.(\d+)\.(.*)$/.exec(key);
  if (m) {
    const [n, j, rest] = [Number(m[1]), Number(m[2]), m[3]];
    if (n % 3 === 0 && rest.startsWith("op.")) return `down_blocks.${n / 3 - 1}.downsamplers.0.conv.${rest.slice(3)}`;
    const b = Math.floor((n - 1) / 3);
    const l = (n - 1) % 3;
    if (j === 0) return `down_blocks.${b}.resnets.${l}.${resnetRename(rest)}`;
    if (j === 1) return `down_blocks.${b}.attentions.${l}.${rest}`;
    return null;
  }
  m = /^middle_block\.(\d)\.(.*)$/.exec(key);
  if (m) {
    const rest = m[2];
    if (m[1] === "0") return `mid_block.resnets.0.${resnetRename(rest)}`;
    if (m[1] === "1") return `mid_block.attentions.0.${rest}`;
    if (m[1] === "2") return `mid_block.resnets.1.${resnetRename(rest)}`;
    return null;
  }
  m = /^output_blocks\.(\d+)\.(\d+)\.(.*)$/.exec(key);
  if (m) {
    const [n, j, rest] = [Number(m[1]), Number(m[2]), m[3]];
    const b = Math.floor(n / 3);
    const l = n % 3;
    if (j === 0) return `up_blocks.${b}.resnets.${l}.${resnetRename(rest)}`;
    if (j === 1 && rest.startsWith("conv.")) return `up_blocks.${b}.upsamplers.0.${rest}`;
    if (j === 1) return `up_blocks.${b}.attentions.${l}.${rest}`;
    if (j === 2) return `up_blocks.${b}.upsamplers.0.${rest}`;
  }
  return null;
}

/** LDM VAE key (without prefix) → diffusers key; decoder side only. */
export function ldmVaeToDiffusers(key: string): string | null {
  if (key.startsWith("post_quant_conv.")) return key;
  if (!key.startsWith("decoder.")) return null;
  const rest = key.slice("decoder.".length);
  const attn = (r: string) =>
    r
      .replace(/^norm\./, "group_norm.")
      .replace(/^q\./, "to_q.")
      .replace(/^k\./, "to_k.")
      .replace(/^v\./, "to_v.")
      .replace(/^proj_out\./, "to_out.0.");

  if (rest.startsWith("conv_in.") || rest.startsWith("conv_out.")) return key;
  if (rest.startsWith("norm_out.")) return `decoder.conv_norm_out.${rest.slice("norm_out.".length)}`;
  let m = /^mid\.block_(\d)\.(.*)$/.exec(rest);
  if (m) return `decoder.mid_block.resnets.${Number(m[1]) - 1}.${resnetRename(m[2])}`;
  m = /^mid\.attn_1\.(.*)$/.exec(rest);
  if (m) return `decoder.mid_block.attentions.0.${attn(m[1])}`;
  m = /^up\.(\d)\.block\.(\d)\.(.*)$/.exec(rest);
  if (m) return `decoder.up_blocks.${3 - Number(m[1])}.resnets.${m[2]}.${resnetRename(m[3])}`;
  m = /^up\.(\d)\.upsample\.conv\.(.*)$/.exec(rest);
  if (m) return `decoder.up_blocks.${3 - Number(m[1])}.upsamplers.0.conv.${m[2]}`;
  return null;
}

/** Older diffusers VAE files name attention projections query/key/value/proj_attn. */
function legacyDiffusersVae(key: string): string {
  return key
    .replace(/\.query\./, ".to_q.")
    .replace(/\.key\./, ".to_k.")
    .replace(/\.value\./, ".to_v.")
    .replace(/\.proj_attn\./, ".to_out.0.");
}

/** VAE attention projections stored as 1×1 convs load as linear weights. */
function squeezeConv1x1(canonical: string, entry: TensorEntry) {
  const isAttnWeight = /attentions\.0\.to_(q|k|v|out\.0)\.weight$/.test(canonical);
  return { shape: isAttnWeight && entry.shape.length === 4 ? entry.shape.slice(0, 2) : entry.shape };
}

// Order matters: the first scheme matching any tensor decides. "diffusers-file" covers a loose
// component file picked out of a diffusers folder.
export const unetSchemes: NameScheme[] = [
  scheme("ldm-single-file", LDM_UNET, ldmUnetToDiffusers),
  { ...scheme("diffusers", "", (k) => k), folder: "unet" },
  scheme("diffusers-file", "", (k) => k),
];

// Standalone VAE files (e.g. vae-ft-mse-840000-ema-pruned): LDM key layout without the
// checkpoint prefix, or a diffusers VAE file outside its folder. They share a few names
// (`decoder.conv_in`, `post_quant_conv`); coverage picks the scheme matching the most tensors.
export const vaeSchemes: NameScheme[] = [
  scheme("ldm-single-file", LDM_VAE, ldmVaeToDiffusers, { transform: squeezeConv1x1 }),
  { ...scheme("diffusers", "", legacyDiffusersVae, { transform: squeezeConv1x1 }), folder: "vae" },
  scheme("ldm-vae-file", "", ldmVaeToDiffusers, { transform: squeezeConv1x1 }),
  scheme("diffusers-vae-file", "", legacyDiffusersVae, { transform: squeezeConv1x1 }),
];

export const textEncoderSchemes: NameScheme[] = [
  scheme("ldm-single-file", LDM_TEXT, (k) => k),
  { ...scheme("diffusers", "text_model.", (k) => k), folder: "text_encoder" },
  scheme("diffusers-file", "text_model.", (k) => k),
];
