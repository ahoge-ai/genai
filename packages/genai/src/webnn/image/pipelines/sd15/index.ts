import { defineFileComponent, defineImagePipeline } from "../../pipeline";
import { sd15Shape } from "./config";
import { detectSd15 } from "./detect";
import { textEncoder } from "./text-encoder";
import { parseClipTokenizer } from "./tokenizer";
import { sd15Schedulers, sd15Txt2img } from "./txt2img";
import { unet } from "./unet";
import { vaeDecoder } from "./vae";

export const tokenizer = defineFileComponent({
  id: "tokenizer",
  label: "Tokenizer",
  folder: "tokenizer",
  layouts: [
    { id: "vocab-merges", files: ["vocab.json", "merges.txt"] },
    { id: "tokenizer-json", files: ["tokenizer.json"] },
  ],
  sources: [
    {
      source: { type: "hf", repo: "openai/clip-vit-large-patch14" },
      files: ["vocab.json", "merges.txt"],
      scheme: "vocab-merges",
    },
  ],
  parse: parseClipTokenizer,
});

export const sd15 = defineImagePipeline({
  id: "sd15",
  name: "Stable Diffusion 1.5",
  components: [textEncoder, unet, vaeDecoder],
  files: [tokenizer],
  shape: sd15Shape,
  requirements: { ops: [] },
  predictionType: "epsilon",
  schedulers: sd15Schedulers,
  diffusersClassNames: ["StableDiffusionPipeline"],
  detect: detectSd15,
  actions: { txt2img: sd15Txt2img },
});
