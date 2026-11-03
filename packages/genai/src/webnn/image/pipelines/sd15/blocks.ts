// SD building blocks written once over an abstract "net" so the same walk produces both the weight
// manifest (values are channel counts) and the WebNN graph (values are operands).

import type { TensorSpec } from "../../../core/component";
import * as nn from "../../../core/nn";

export interface Net<T> {
  conv(name: string, x: T, cin: number, cout: number, k: 1 | 3, stride?: 1 | 2): T;
  groupNormSilu(name: string, x: T, c: number): T;
  resnet(name: string, x: T, cin: number, cout: number): T;
  /** UNet spatial transformer (self-attn, cross-attn, GEGLU feed-forward). */
  transformer(name: string, x: T, c: number): T;
  /** VAE single-head self-attention. */
  vaeAttention(name: string, x: T, c: number): T;
  concat(a: T, b: T): T;
  upsample(x: T): T;
}

const NOMINAL: MLOperandDataType = "float16";

/** Records weight names and shapes; values are channel counts. */
export class ManifestNet implements Net<number> {
  readonly weights: Record<string, TensorSpec> = {};

  constructor(private readonly opts: { temb?: number; context?: number } = {}) {}

  add(name: string, shape: number[]) {
    this.weights[name] = { dataType: NOMINAL, shape };
  }
  norm(name: string, c: number) {
    this.add(`${name}.weight`, [c]);
    this.add(`${name}.bias`, [c]);
  }
  linear(name: string, cin: number, cout: number, bias = true) {
    this.add(`${name}.weight`, [cout, cin]);
    if (bias) this.add(`${name}.bias`, [cout]);
  }

  conv(name: string, _x: number, cin: number, cout: number, k: 1 | 3) {
    this.add(`${name}.weight`, [cout, cin, k, k]);
    this.add(`${name}.bias`, [cout]);
    return cout;
  }
  groupNormSilu(name: string, x: number, c: number) {
    this.norm(name, c);
    return x;
  }
  resnet(name: string, x: number, cin: number, cout: number) {
    this.norm(`${name}.norm1`, cin);
    this.conv(`${name}.conv1`, x, cin, cout, 3);
    if (this.opts.temb) this.linear(`${name}.time_emb_proj`, this.opts.temb, cout);
    this.norm(`${name}.norm2`, cout);
    this.conv(`${name}.conv2`, x, cout, cout, 3);
    if (cin !== cout) this.conv(`${name}.conv_shortcut`, x, cin, cout, 1);
    return cout;
  }
  transformer(name: string, x: number, c: number) {
    const ctx = this.opts.context!;
    this.norm(`${name}.norm`, c);
    this.conv(`${name}.proj_in`, x, c, c, 1);
    const t = `${name}.transformer_blocks.0`;
    this.norm(`${t}.norm1`, c);
    for (const p of ["to_q", "to_k", "to_v"]) this.linear(`${t}.attn1.${p}`, c, c, false);
    this.linear(`${t}.attn1.to_out.0`, c, c);
    this.norm(`${t}.norm2`, c);
    this.linear(`${t}.attn2.to_q`, c, c, false);
    this.linear(`${t}.attn2.to_k`, ctx, c, false);
    this.linear(`${t}.attn2.to_v`, ctx, c, false);
    this.linear(`${t}.attn2.to_out.0`, c, c);
    this.norm(`${t}.norm3`, c);
    this.linear(`${t}.ff.net.0.proj`, c, c * 8);
    this.linear(`${t}.ff.net.2`, c * 4, c);
    this.conv(`${name}.proj_out`, x, c, c, 1);
    return x;
  }
  vaeAttention(name: string, x: number, c: number) {
    this.norm(`${name}.group_norm`, c);
    for (const p of ["to_q", "to_k", "to_v", "to_out.0"]) this.linear(`${name}.${p}`, c, c);
    return x;
  }
  concat(a: number, b: number) {
    return a + b;
  }
  upsample(x: number) {
    return x;
  }
}

export interface GraphNetOptions {
  groups: number;
  resnetEps: number;
  /** Group-norm epsilon for transformer/attention inputs. */
  attnEps: number;
  heads?: number;
  /** silu(time embedding) [1, D], for resnets with time_emb_proj. */
  tembAct?: MLOperand;
  /** Cross-attention context [B, L, D]. */
  context?: MLOperand;
}

/** Builds the WebNN graph; values are operands. */
export class GraphNet implements Net<MLOperand> {
  constructor(
    private readonly b: MLGraphBuilder,
    private readonly w: (name: string) => MLOperand,
    private readonly o: GraphNetOptions,
  ) {}

  private gn(name: string, x: MLOperand, eps: number) {
    return nn.groupNorm(this.b, x, this.o.groups, this.w(`${name}.weight`), this.w(`${name}.bias`), eps);
  }
  private lin(name: string, x: MLOperand, bias = true) {
    return nn.linear(this.b, x, this.w(`${name}.weight`), bias ? this.w(`${name}.bias`) : undefined);
  }
  private ln(name: string, x: MLOperand) {
    return nn.layerNorm(this.b, x, this.w(`${name}.weight`), this.w(`${name}.bias`), 1e-5);
  }
  /** [B, C, H, W] → [B, H·W, C] and back. */
  private toTokens(x: MLOperand) {
    const [n, c, h, w] = x.shape;
    return this.b.transpose(this.b.reshape(x, [n, c, h * w]), { permutation: [0, 2, 1] });
  }
  private fromTokens(x: MLOperand, shape: readonly number[]) {
    const [n, c, h, w] = shape;
    return this.b.reshape(this.b.transpose(x, { permutation: [0, 2, 1] }), [n, c, h, w]);
  }

  conv(name: string, x: MLOperand, _cin: number, _cout: number, k: 1 | 3, stride: 1 | 2 = 1) {
    return nn.conv2d(this.b, x, this.w(`${name}.weight`), this.w(`${name}.bias`), { padding: k === 3 ? 1 : 0, stride });
  }
  groupNormSilu(name: string, x: MLOperand) {
    return nn.silu(this.b, this.gn(name, x, this.o.resnetEps));
  }
  resnet(name: string, x: MLOperand, cin: number, cout: number) {
    const { b } = this;
    let h = this.conv(`${name}.conv1`, nn.silu(b, this.gn(`${name}.norm1`, x, this.o.resnetEps)), cin, cout, 3);
    if (this.o.tembAct) {
      const t = this.lin(`${name}.time_emb_proj`, this.o.tembAct);
      h = b.add(h, b.reshape(t, [1, cout, 1, 1]));
    }
    h = this.conv(`${name}.conv2`, nn.silu(b, this.gn(`${name}.norm2`, h, this.o.resnetEps)), cout, cout, 3);
    const skip = cin !== cout ? this.conv(`${name}.conv_shortcut`, x, cin, cout, 1) : x;
    return b.add(skip, h);
  }
  transformer(name: string, x: MLOperand, c: number) {
    const { b } = this;
    const heads = this.o.heads!;
    let h = this.conv(`${name}.proj_in`, this.gn(`${name}.norm`, x, this.o.attnEps), c, c, 1);
    h = this.toTokens(h);
    const t = `${name}.transformer_blocks.0`;
    const self = this.ln(`${t}.norm1`, h);
    h = b.add(
      h,
      this.lin(
        `${t}.attn1.to_out.0`,
        nn.attention(b, this.lin(`${t}.attn1.to_q`, self, false), this.lin(`${t}.attn1.to_k`, self, false), this.lin(`${t}.attn1.to_v`, self, false), heads),
      ),
    );
    const cross = this.ln(`${t}.norm2`, h);
    const ctx = this.o.context!;
    h = b.add(
      h,
      this.lin(
        `${t}.attn2.to_out.0`,
        nn.attention(b, this.lin(`${t}.attn2.to_q`, cross, false), this.lin(`${t}.attn2.to_k`, ctx, false), this.lin(`${t}.attn2.to_v`, ctx, false), heads),
      ),
    );
    const ff = nn.geglu(b, this.ln(`${t}.norm3`, h), this.w(`${t}.ff.net.0.proj.weight`), this.w(`${t}.ff.net.0.proj.bias`));
    h = b.add(h, this.lin(`${t}.ff.net.2`, ff));
    h = this.conv(`${name}.proj_out`, this.fromTokens(h, x.shape), c, c, 1);
    return b.add(x, h);
  }
  vaeAttention(name: string, x: MLOperand) {
    const { b } = this;
    const h = this.toTokens(this.gn(`${name}.group_norm`, x, this.o.attnEps));
    const out = nn.attention(b, this.lin(`${name}.to_q`, h), this.lin(`${name}.to_k`, h), this.lin(`${name}.to_v`, h), 1);
    return b.add(x, this.fromTokens(this.lin(`${name}.to_out.0`, out), x.shape));
  }
  concat(a: MLOperand, c: MLOperand) {
    return this.b.concat([a, c], 1);
  }
  upsample(x: MLOperand) {
    return nn.upsampleNearest2x(this.b, x);
  }
}
