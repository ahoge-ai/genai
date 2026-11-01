// Graph-building layer helpers shared by pipelines. Activations are NCHW; linear weights are
// [out, in] (PyTorch layout) and transposed in-graph.

import { typedArray } from "../weights/convert";

type B = MLGraphBuilder;
type Op = MLOperand;

export function scalar(b: B, value: number, type: MLOperandDataType): Op {
  return b.constant({ dataType: type, shape: [1] }, typedArray(type, [value]));
}

export function constantOf(b: B, values: ArrayLike<number>, shape: number[], type: MLOperandDataType): Op {
  return b.constant({ dataType: type, shape }, typedArray(type, values));
}

export function linear(b: B, x: Op, weight: Op, bias?: Op): Op {
  const y = b.matmul(x, b.transpose(weight));
  return bias ? b.add(y, bias) : y;
}

export function conv2d(
  b: B,
  x: Op,
  weight: Op,
  bias?: Op,
  options: { padding?: number; stride?: number } = {},
): Op {
  const p = options.padding ?? 0;
  const s = options.stride ?? 1;
  return b.conv2d(x, weight, { padding: [p, p, p, p], strides: [s, s], bias });
}

/** Group normalization over NCHW input via reshape → layerNormalization → reshape. */
export function groupNorm(b: B, x: Op, groups: number, scale: Op, bias: Op, epsilon = 1e-5): Op {
  const [n, c, h, w] = x.shape;
  const grouped = b.reshape(x, [n, groups, (c / groups) * h * w]);
  const normed = b.reshape(b.layerNormalization(grouped, { axes: [2], epsilon }), [n, c, h, w]);
  return b.add(b.mul(normed, b.reshape(scale, [1, c, 1, 1])), b.reshape(bias, [1, c, 1, 1]));
}

export function layerNorm(b: B, x: Op, scale: Op, bias: Op, epsilon = 1e-5): Op {
  return b.layerNormalization(x, { axes: [x.shape.length - 1], scale, bias, epsilon });
}

export function silu(b: B, x: Op): Op {
  return b.mul(x, b.sigmoid(x));
}

export function quickGelu(b: B, x: Op): Op {
  return b.mul(x, b.sigmoid(b.mul(x, scalar(b, 1.702, x.dataType))));
}

/** GEGLU feed-forward projection: split linear output in half, `a * gelu(gate)`. */
export function geglu(b: B, x: Op, weight: Op, bias: Op): Op {
  const h = linear(b, x, weight, bias);
  const [a, gate] = b.split(h, 2, { axis: h.shape.length - 1 });
  return b.mul(a, b.gelu(gate));
}

/**
 * Multi-head scaled dot-product attention. q: [B, Lq, D], k/v: [B, Lk, D]. `mask` is added to the
 * scores (e.g. a causal mask of 0 / -inf with shape [Lq, Lk]).
 */
export function attention(b: B, q: Op, k: Op, v: Op, heads: number, mask?: Op): Op {
  const [batch, lq, dim] = q.shape;
  const lk = k.shape[1];
  const d = dim / heads;
  const split = (x: Op, len: number) =>
    b.transpose(b.reshape(x, [batch, len, heads, d]), { permutation: [0, 2, 1, 3] });
  const qh = split(q, lq);
  const kh = b.transpose(b.reshape(k, [batch, lk, heads, d]), { permutation: [0, 2, 3, 1] });
  const vh = split(v, lk);
  let scores = b.mul(b.matmul(qh, kh), scalar(b, 1 / Math.sqrt(d), q.dataType));
  if (mask) scores = b.add(scores, mask);
  const out = b.matmul(b.softmax(scores, 3), vh);
  return b.reshape(b.transpose(out, { permutation: [0, 2, 1, 3] }), [batch, lq, dim]);
}

export function upsampleNearest2x(b: B, x: Op): Op {
  return b.resample2d(x, { mode: "nearest-neighbor", scales: [2, 2], axes: [2, 3] });
}

/**
 * Sinusoidal timestep embedding (diffusers `Timesteps` with flip_sin_to_cos, shift 0): t [1] →
 * [1, dim] as [cos, sin].
 */
export function timestepEmbedding(b: B, t: Op, dim: number): Op {
  const half = dim / 2;
  const freqs = Array.from({ length: half }, (_, i) => Math.exp((-Math.log(10000) * i) / half));
  const args = b.mul(b.reshape(t, [1, 1]), constantOf(b, freqs, [1, half], t.dataType));
  return b.concat([b.cos(args), b.sin(args)], 1);
}

/** Causal attention mask [len, len]: 0 on/below the diagonal, a large negative value above. */
export function causalMask(b: B, len: number, type: MLOperandDataType): Op {
  const values = new Float32Array(len * len);
  for (let i = 0; i < len; i++) for (let j = i + 1; j < len; j++) values[i * len + j] = type === "float16" ? -65504 : -1e9;
  return constantOf(b, values, [len, len], type);
}
