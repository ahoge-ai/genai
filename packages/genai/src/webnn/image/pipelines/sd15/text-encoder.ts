import { defineComponent, type TensorSpec } from "../../../core/component";
import * as nn from "../../../core/nn";
import { textConfig as cfg } from "./config";
import { textEncoderSchemes } from "./mapping";
import { textEncoderSources } from "./sources";

function manifest(): Record<string, TensorSpec> {
  const weights: Record<string, TensorSpec> = {};
  const add = (name: string, shape: number[]) => (weights[name] = { dataType: "float16", shape });
  const linear = (name: string, cin: number, cout: number) => {
    add(`${name}.weight`, [cout, cin]);
    add(`${name}.bias`, [cout]);
  };
  const norm = (name: string) => {
    add(`${name}.weight`, [cfg.hidden]);
    add(`${name}.bias`, [cfg.hidden]);
  };
  add("embeddings.token_embedding.weight", [cfg.vocabSize, cfg.hidden]);
  add("embeddings.position_embedding.weight", [cfg.maxLength, cfg.hidden]);
  for (let i = 0; i < cfg.layers; i++) {
    const l = `encoder.layers.${i}`;
    for (const p of ["q_proj", "k_proj", "v_proj", "out_proj"]) linear(`${l}.self_attn.${p}`, cfg.hidden, cfg.hidden);
    norm(`${l}.layer_norm1`);
    linear(`${l}.mlp.fc1`, cfg.hidden, cfg.intermediate);
    linear(`${l}.mlp.fc2`, cfg.intermediate, cfg.hidden);
    norm(`${l}.layer_norm2`);
  }
  norm("final_layer_norm");
  return weights;
}

/** CLIP ViT-L/14 text encoder → last hidden state after the final layer norm. */
export const textEncoder = defineComponent({
  id: "text_encoder",
  label: "Text encoder",
  inputs: () => ({ input_ids: { dataType: "int32", shape: [1, cfg.maxLength] } }),
  outputs: ({ computeType }) => ({ hidden_states: { dataType: computeType, shape: [1, cfg.maxLength, cfg.hidden] } }),
  weights: manifest(),
  mapping: textEncoderSchemes,
  sources: textEncoderSources,
  ops: ["gather", "add", "mul", "matmul", "transpose", "reshape", "softmax", "sigmoid", "layerNormalization"],
  shapeDependent: false,
  precision: { prefer: ["float16", "float32"] },
  build(b, inputs, w) {
    const lin = (name: string, x: MLOperand) => nn.linear(b, x, w(`${name}.weight`), w(`${name}.bias`));
    const ln = (name: string, x: MLOperand) => nn.layerNorm(b, x, w(`${name}.weight`), w(`${name}.bias`), cfg.eps);
    const type = w("embeddings.token_embedding.weight").dataType;

    let x = b.gather(w("embeddings.token_embedding.weight"), inputs.input_ids, { axis: 0 });
    x = b.add(x, b.reshape(w("embeddings.position_embedding.weight"), [1, cfg.maxLength, cfg.hidden]));
    const mask = nn.causalMask(b, cfg.maxLength, type);

    for (let i = 0; i < cfg.layers; i++) {
      const l = `encoder.layers.${i}`;
      const h = ln(`${l}.layer_norm1`, x);
      const attn = nn.attention(
        b,
        lin(`${l}.self_attn.q_proj`, h),
        lin(`${l}.self_attn.k_proj`, h),
        lin(`${l}.self_attn.v_proj`, h),
        cfg.heads,
        mask,
      );
      x = b.add(x, lin(`${l}.self_attn.out_proj`, attn));
      const mlp = lin(`${l}.mlp.fc2`, nn.quickGelu(b, lin(`${l}.mlp.fc1`, ln(`${l}.layer_norm2`, x))));
      x = b.add(x, mlp);
    }
    return { hidden_states: ln("final_layer_norm", x) };
  },
});
