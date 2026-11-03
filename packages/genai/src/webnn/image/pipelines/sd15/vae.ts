import { defineComponent } from "../../../core/component";
import { GraphNet, ManifestNet, type Net } from "./blocks";
import { vaeConfig as cfg } from "./config";
import { vaeSchemes } from "./mapping";
import { vaeSources } from "./sources";

/** AutoencoderKL decoder walk (diffusers module names), including post_quant_conv. */
export function vaeDecoderWalk<T>(net: Net<T>, latent: T): T {
  const reversed = [...cfg.blockOut].reverse();
  let x = net.conv("post_quant_conv", latent, cfg.latentChannels, cfg.latentChannels, 1);
  let ch = reversed[0];
  x = net.conv("decoder.conv_in", x, cfg.latentChannels, ch, 3);
  x = net.resnet("decoder.mid_block.resnets.0", x, ch, ch);
  x = net.vaeAttention("decoder.mid_block.attentions.0", x, ch);
  x = net.resnet("decoder.mid_block.resnets.1", x, ch, ch);

  reversed.forEach((out, i) => {
    for (let l = 0; l <= cfg.layersPerBlock; l++) {
      x = net.resnet(`decoder.up_blocks.${i}.resnets.${l}`, x, ch, out);
      ch = out;
    }
    if (i < reversed.length - 1) x = net.conv(`decoder.up_blocks.${i}.upsamplers.0.conv`, net.upsample(x), ch, ch, 3);
  });

  x = net.groupNormSilu("decoder.conv_norm_out", x, ch);
  return net.conv("decoder.conv_out", x, ch, 3, 3);
}

function manifest() {
  const net = new ManifestNet();
  vaeDecoderWalk(net, cfg.latentChannels);
  return net.weights;
}

export const vaeDecoder = defineComponent({
  id: "vae_decoder",
  label: "VAE decoder",
  inputs: ({ shape, computeType }) => ({
    latent: {
      dataType: computeType,
      shape: [1, cfg.latentChannels, shape.height / cfg.scaleFactor, shape.width / cfg.scaleFactor],
    },
  }),
  outputs: ({ shape, computeType }) => ({
    image: { dataType: computeType, shape: [1, 3, shape.height, shape.width] },
  }),
  weights: manifest(),
  mapping: vaeSchemes,
  sources: vaeSources,
  ops: ["conv2d", "add", "mul", "matmul", "transpose", "reshape", "softmax", "sigmoid", "layerNormalization", "resample2d"],
  shapeDependent: true,
  // The SD VAE can overflow in fp16 on some inputs; if artifacts appear, require float32 here.
  precision: { prefer: ["float16", "float32"], reason: "memory; known fp16 overflow risk in the SD VAE" },
  build(b, inputs, w) {
    const net = new GraphNet(b, w, { groups: cfg.groups, resnetEps: cfg.eps, attnEps: cfg.eps });
    return { image: vaeDecoderWalk(net, inputs.latent) };
  },
});
