import { defineComponent } from "../../../core/component";
import * as nn from "../../../core/nn";
import { GraphNet, ManifestNet, type Net } from "./blocks";
import { unetConfig as cfg, vaeConfig } from "./config";
import { unetSchemes } from "./mapping";
import { unetSources } from "./sources";

/** UNet2DConditionModel walk (diffusers module names), shared by manifest and graph. */
export function unetWalk<T>(net: Net<T>, sample: T): T {
  const { blockOut, crossAttnDown, crossAttnUp, layersPerBlock } = cfg;
  let x = net.conv("conv_in", sample, cfg.inChannels, blockOut[0], 3);
  let ch: number = blockOut[0];
  const skips: [T, number][] = [[x, ch]];

  blockOut.forEach((out, b) => {
    for (let l = 0; l < layersPerBlock; l++) {
      x = net.resnet(`down_blocks.${b}.resnets.${l}`, x, ch, out);
      ch = out;
      if (crossAttnDown[b]) x = net.transformer(`down_blocks.${b}.attentions.${l}`, x, ch);
      skips.push([x, ch]);
    }
    if (b < blockOut.length - 1) {
      x = net.conv(`down_blocks.${b}.downsamplers.0.conv`, x, ch, ch, 3, 2);
      skips.push([x, ch]);
    }
  });

  x = net.resnet("mid_block.resnets.0", x, ch, ch);
  x = net.transformer("mid_block.attentions.0", x, ch);
  x = net.resnet("mid_block.resnets.1", x, ch, ch);

  [...blockOut].reverse().forEach((out, b) => {
    for (let l = 0; l <= layersPerBlock; l++) {
      const [skip, skipCh] = skips.pop()!;
      x = net.concat(x, skip);
      x = net.resnet(`up_blocks.${b}.resnets.${l}`, x, ch + skipCh, out);
      ch = out;
      if (crossAttnUp[b]) x = net.transformer(`up_blocks.${b}.attentions.${l}`, x, ch);
    }
    if (b < blockOut.length - 1) {
      x = net.conv(`up_blocks.${b}.upsamplers.0.conv`, net.upsample(x), ch, ch, 3);
    }
  });

  x = net.groupNormSilu("conv_norm_out", x, ch);
  return net.conv("conv_out", x, ch, cfg.outChannels, 3);
}

function manifest() {
  const net = new ManifestNet({ temb: cfg.timeEmbedDim, context: cfg.crossAttentionDim });
  const base = cfg.blockOut[0];
  net.linear("time_embedding.linear_1", base, cfg.timeEmbedDim);
  net.linear("time_embedding.linear_2", cfg.timeEmbedDim, cfg.timeEmbedDim);
  unetWalk(net, cfg.inChannels);
  return net.weights;
}

export const unet = defineComponent({
  id: "unet",
  label: "UNet",
  inputs: ({ shape, computeType }) => {
    const h = shape.height / vaeConfig.scaleFactor;
    const w = shape.width / vaeConfig.scaleFactor;
    return {
      sample: { dataType: computeType, shape: [2, cfg.inChannels, h, w] },
      timestep: { dataType: computeType, shape: [1] },
      encoder_hidden_states: { dataType: computeType, shape: [2, 77, cfg.crossAttentionDim] },
    };
  },
  outputs: ({ shape, computeType }) => ({
    noise_pred: {
      dataType: computeType,
      shape: [2, cfg.outChannels, shape.height / vaeConfig.scaleFactor, shape.width / vaeConfig.scaleFactor],
    },
  }),
  weights: manifest(),
  mapping: unetSchemes,
  sources: unetSources,
  ops: [
    "conv2d", "add", "mul", "matmul", "transpose", "reshape", "concat", "split", "softmax", "sigmoid",
    "gelu", "layerNormalization", "resample2d", "sin", "cos",
  ],
  shapeDependent: true,
  precision: { prefer: ["float16", "float32"], reason: "fp16 halves UNet memory (~1.7 GB)" },
  build(b, inputs, w) {
    const lin = (name: string, x: MLOperand) => nn.linear(b, x, w(`${name}.weight`), w(`${name}.bias`));
    const t = nn.timestepEmbedding(b, inputs.timestep, cfg.blockOut[0]);
    const temb = lin("time_embedding.linear_2", nn.silu(b, lin("time_embedding.linear_1", t)));
    const net = new GraphNet(b, w, {
      groups: cfg.groups,
      resnetEps: cfg.eps,
      attnEps: cfg.transformerEps,
      heads: cfg.heads,
      tembAct: nn.silu(b, temb),
      context: inputs.encoder_hidden_states,
    });
    return { noise_pred: unetWalk(net, inputs.sample) };
  },
});
