import { implementTask, txt2img } from "../../../../protocol";
import { throwIfAborted, yieldToEventLoop } from "../../../core/runtime/scheduling";
import { toFloat32Array, typedArray } from "../../../core/weights/convert";
import { defineAction, type ActionContext } from "../../pipeline";
import { schedulerField } from "../../schedulers";
import { sizeFields } from "../../shape";
import { sd15Shape, textConfig, unetConfig, vaeConfig } from "./config";
import type { ClipTokenizer } from "./tokenizer";

export const sd15Schedulers = { compatible: ["euler", "euler_a", "ddim", "dpmpp_2m"], default: "euler" };

const input = implementTask(txt2img, {
  restrict: sizeFields(sd15Shape),
  extend: { scheduler: schedulerField(sd15Schedulers) },
});

async function readFloat(ctx: ActionContext, tensor: MLTensor, type: MLOperandDataType): Promise<Float32Array> {
  const data = toFloat32Array(await ctx.read(tensor), type);
  tensor.destroy();
  return data;
}

async function encodePrompt(ctx: ActionContext, tokenizer: ClipTokenizer, text: string, field: string): Promise<Float32Array> {
  const { ids, tokens, truncated } = tokenizer.encode(text);
  if (truncated) {
    ctx.warn("prompt-truncated", `${field === "prompt" ? "Prompt" : "Negative prompt"} truncated to ${textConfig.maxLength - 2} tokens`, {
      field,
      tokens,
      limit: textConfig.maxLength - 2,
    });
  }
  const idsTensor = await ctx.tensor({ dataType: "int32", shape: [1, textConfig.maxLength] }, ids);
  const { hidden_states } = await ctx.dispatch("text_encoder", { input_ids: idsTensor });
  idsTensor.destroy();
  return readFloat(ctx, hidden_states, ctx.computeType("text_encoder"));
}

export const sd15Txt2img = defineAction({
  label: "Text to image",
  task: txt2img.id,
  input,
  output: txt2img.output,
  async run(ctx, p) {
    await ctx.ensureShape({ width: p.width, height: p.height });

    ctx.progress({ stage: "encode" });
    const tokenizer = ctx.file<ClipTokenizer>("tokenizer");
    const uncond = await encodePrompt(ctx, tokenizer, p.negativePrompt, "negativePrompt");
    const cond = await encodePrompt(ctx, tokenizer, p.prompt, "prompt");
    const unetType = ctx.computeType("unet");
    const context = new Float32Array(uncond.length * 2);
    context.set(uncond, 0);
    context.set(cond, uncond.length);
    const contextTensor = await ctx.tensor(
      { dataType: unetType, shape: [2, textConfig.maxLength, unetConfig.crossAttentionDim] },
      typedArray(unetType, context),
    );

    const h = p.height / vaeConfig.scaleFactor;
    const w = p.width / vaeConfig.scaleFactor;
    const size = unetConfig.inChannels * h * w;
    const scheduler = ctx.scheduler(p.scheduler, p.steps);
    const rng = ctx.rng(p.seed);
    let latents: Float32Array = rng.fillNormal(new Float32Array(size)).map((v) => v * scheduler.initNoiseSigma);

    const total = scheduler.timesteps.length;
    const batch = new Float32Array(size * 2);
    try {
      for (let i = 0; i < total; i++) {
        throwIfAborted(ctx.signal);
        const scaled = scheduler.scaleInput(latents, i);
        batch.set(scaled, 0);
        batch.set(scaled, size);
        const sample = await ctx.tensor({ dataType: unetType, shape: [2, unetConfig.inChannels, h, w] }, typedArray(unetType, batch));
        const timestep = await ctx.tensor({ dataType: unetType, shape: [1] }, typedArray(unetType, [scheduler.timesteps[i]]));
        const { noise_pred } = await ctx.dispatch("unet", { sample, timestep, encoder_hidden_states: contextTensor });
        sample.destroy();
        timestep.destroy();
        const pred = await readFloat(ctx, noise_pred, unetType);
        const eps = new Float32Array(size);
        for (let j = 0; j < size; j++) eps[j] = pred[j] + p.guidanceScale * (pred[size + j] - pred[j]);
        latents = scheduler.step(eps, i, latents, rng);
        ctx.progress({ stage: "denoise", step: i + 1, total });
        await yieldToEventLoop();
      }
    } finally {
      contextTensor.destroy();
    }

    ctx.progress({ stage: "decode" });
    const vaeType = ctx.computeType("vae_decoder");
    const latentTensor = await ctx.tensor(
      { dataType: vaeType, shape: [1, vaeConfig.latentChannels, h, w] },
      typedArray(vaeType, latents.map((v) => v / vaeConfig.scalingFactor)),
    );
    const { image } = await ctx.dispatch("vae_decoder", { latent: latentTensor });
    latentTensor.destroy();
    const pixels = await readFloat(ctx, image, vaeType);

    const plane = p.width * p.height;
    const rgba = new Uint8ClampedArray(plane * 4);
    for (let i = 0; i < plane; i++) {
      for (let c = 0; c < 3; c++) rgba[i * 4 + c] = Math.round(((pixels[c * plane + i] + 1) / 2) * 255);
      rgba[i * 4 + 3] = 255;
    }
    const data = await ctx.encodePng(rgba, p.width, p.height);
    return { image: { mimeType: "image/png" as const, width: p.width, height: p.height, data } };
  },
});
