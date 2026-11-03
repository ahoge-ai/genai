import type { ShapeConstraint } from "../../pipeline";

/** CLIP ViT-L/14 text tower. */
export const textConfig = {
  vocabSize: 49408,
  maxLength: 77,
  hidden: 768,
  intermediate: 3072,
  layers: 12,
  heads: 12,
  eps: 1e-5,
} as const;

/** UNet2DConditionModel for SD1.x. */
export const unetConfig = {
  inChannels: 4,
  outChannels: 4,
  blockOut: [320, 640, 1280, 1280],
  /** Down blocks with cross-attention (the last one has none). */
  crossAttnDown: [true, true, true, false],
  /** Up blocks with cross-attention (the first one has none). */
  crossAttnUp: [false, true, true, true],
  layersPerBlock: 2,
  heads: 8,
  crossAttentionDim: 768,
  timeEmbedDim: 1280,
  groups: 32,
  eps: 1e-5,
  transformerEps: 1e-6,
} as const;

/** AutoencoderKL decoder for SD1.x. */
export const vaeConfig = {
  latentChannels: 4,
  blockOut: [128, 256, 512, 512],
  layersPerBlock: 2,
  groups: 32,
  eps: 1e-6,
  scalingFactor: 0.18215,
  /** Spatial downscale between image and latent. */
  scaleFactor: 8,
} as const;

/** Image sides must be multiples of 8 (VAE) × 2³ (three UNet downsamples) = 64. */
const multiple = vaeConfig.scaleFactor * 2 ** (unetConfig.blockOut.length - 1);

export const sd15Shape: ShapeConstraint = {
  width: { multipleOf: multiple, min: 256, max: 1024, default: 512 },
  height: { multipleOf: multiple, min: 256, max: 1024, default: 512 },
};
