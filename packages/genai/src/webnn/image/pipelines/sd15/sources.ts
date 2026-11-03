import type { ComponentSource } from "../../../core/component";

const SD15 = { type: "hf", repo: "stable-diffusion-v1-5/stable-diffusion-v1-5" } as const;

/** Exact fp16 files from the reference diffusers repo, located with the `diffusers` folder scheme. */
const diffusers = (folder: string, weights: string): ComponentSource[] => [
  { source: SD15, files: [`${folder}/config.json`, `${folder}/${weights}`], scheme: "diffusers" },
];

export const textEncoderSources = diffusers("text_encoder", "model.fp16.safetensors");
export const unetSources = diffusers("unet", "diffusion_pytorch_model.fp16.safetensors");
export const vaeSources = diffusers("vae", "diffusion_pytorch_model.fp16.safetensors");
