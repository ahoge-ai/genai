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

/** SD1.x: 4-channel UNet with 768-wide cross-attention (SD2 is 1024, SDXL 2048). */
export function detectSd15(index: SourceIndex): DetectResult | null {
  const convIn = find(unet, index, "conv_in.weight");
  const crossK = find(unet, index, "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight");
  if (convIn || crossK) {
    if (crossK && crossK.shape[1] !== unetConfig.crossAttentionDim) return null;
    const channels = convIn?.shape[1];
    if (channels === 9) {
      return {
        variant: { id: "inpainting", supported: false, reason: "Inpainting UNet (9 input channels) is not supported yet" },
        confidence: "exact",
      };
    }
    if (channels !== undefined && channels !== unetConfig.inChannels) return null;
    return { confidence: crossK ? "exact" : "likely" };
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
