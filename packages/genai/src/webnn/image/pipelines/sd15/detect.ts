import type { Component } from "../../../core/component";
import { entriesForScheme } from "../../../core/weights/naming";
import type { SourceIndex, TensorEntry } from "../../../core/weights/readers";
import type { DetectResult } from "../../pipeline";
import { textConfig, unetConfig } from "./config";
import { textEncoder } from "./text-encoder";
import { unet } from "./unet";
import { vaeDecoder } from "./vae";

function find(component: Component, index: SourceIndex, canonical: string): TensorEntry | undefined {
  for (const scheme of component.mapping) {
    const hit = entriesForScheme(scheme, index.entries).find((e) => scheme.match(e.name) === canonical);
    if (hit) return hit;
  }
  return undefined;
}

const VARIANTS: Record<number, NonNullable<DetectResult["variant"]>> = {
  9: { id: "inpainting", supported: false, reason: "Inpainting UNet (9 input channels) is not supported yet" },
  8: { id: "instruct-pix2pix", supported: false, reason: "InstructPix2Pix UNet (8 input channels) is not supported yet" },
};

/** UNet input channels → variant: 4 standard, 9 inpainting, 8 instruct-pix2pix; others are not SD1.5. */
function byChannels(channels: number | undefined, confidence: DetectResult["confidence"]): DetectResult | null {
  if (channels === undefined || channels === unetConfig.inChannels) return { confidence };
  const variant = VARIANTS[channels];
  return variant ? { variant, confidence } : null;
}

/**
 * SD1.x: 4-channel UNet with 768-wide cross-attention (SD2 is 1024, SDXL 2048). Diffusers folders
 * are judged by `unet/config.json`, since `StableDiffusionPipeline` is also SD2's class name.
 */
export function detectSd15(index: SourceIndex): DetectResult | null {
  const unetGroup = index.folders.flatMap((f) => f.groups).find((g) => g.path === "unet");
  const config = unetGroup?.config as { in_channels?: unknown; cross_attention_dim?: unknown } | undefined;
  if (config && (config.in_channels !== undefined || config.cross_attention_dim !== undefined)) {
    const cross = Array.isArray(config.cross_attention_dim) ? config.cross_attention_dim[0] : config.cross_attention_dim;
    if (cross !== undefined && cross !== unetConfig.crossAttentionDim) return null;
    return byChannels(typeof config.in_channels === "number" ? config.in_channels : undefined, "exact");
  }

  const convIn = find(unet, index, "conv_in.weight");
  const crossK = find(unet, index, "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight");
  if (convIn || crossK) {
    if (crossK && crossK.shape[1] !== unetConfig.crossAttentionDim) return null;
    return byChannels(convIn?.shape[1], crossK ? "exact" : "likely");
  }

  // No UNet: a lone text encoder or VAE that fits SD1.5 still identifies the pipeline.
  const tokens = find(textEncoder, index, "embeddings.token_embedding.weight");
  if (tokens && tokens.shape[0] === textConfig.vocabSize && tokens.shape[1] === textConfig.hidden) {
    return { confidence: "likely" };
  }
  const vaeIn = find(vaeDecoder, index, "decoder.conv_in.weight");
  if (vaeIn && vaeIn.shape[0] === 512 && vaeIn.shape[1] === 4) return { confidence: "likely" };
  return null;
}
