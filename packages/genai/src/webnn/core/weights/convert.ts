import type { TensorDataType } from "./readers/types";

const F16_MAX = 65504;
const hasFloat16Array = typeof (globalThis as { Float16Array?: unknown }).Float16Array === "function";

export interface ConvertResult {
  data: ArrayBufferView;
  /** Values clamped to the float16 range (f32/bf16 → f16 only). */
  overflows: number;
}

export const conversions: Partial<Record<TensorDataType, MLOperandDataType[]>> = {
  float16: ["float16", "float32"],
  float32: ["float32", "float16"],
  bfloat16: ["float32", "float16"],
  float64: ["float32", "float16"],
  int32: ["int32"],
  int64: ["int64", "int32"],
};

export function canConvert(from: TensorDataType, to: MLOperandDataType): boolean {
  return conversions[from]?.includes(to) ?? false;
}

/** Convert raw little-endian tensor bytes to `to`. Copies, so the input buffer can be dropped. */
export function convert(bytes: Uint8Array, from: TensorDataType, to: MLOperandDataType): ConvertResult {
  if (!canConvert(from, to)) throw new TypeError(`Cannot convert ${from} to ${to}`);
  const aligned = alignedCopy(bytes);
  if (from === to) return { data: typedView(aligned, to), overflows: 0 };

  if (from === "int64" && to === "int32") {
    const src = new BigInt64Array(aligned);
    return { data: Int32Array.from(src, (v) => Number(v)), overflows: 0 };
  }

  const f32 = toFloat32(aligned, from);
  if (to === "float32") return { data: f32, overflows: 0 };

  let overflows = 0;
  for (let i = 0; i < f32.length; i++) {
    const v = f32[i];
    if (v > F16_MAX) (f32[i] = F16_MAX), overflows++;
    else if (v < -F16_MAX) (f32[i] = -F16_MAX), overflows++;
  }
  return { data: toFloat16(f32), overflows };
}

function toFloat32(buffer: ArrayBuffer, from: TensorDataType): Float32Array {
  switch (from) {
    case "float32":
      return new Float32Array(buffer);
    case "float64":
      return Float32Array.from(new Float64Array(buffer));
    case "bfloat16": {
      const src = new Uint16Array(buffer);
      const out = new Uint32Array(src.length);
      for (let i = 0; i < src.length; i++) out[i] = src[i] << 16;
      return new Float32Array(out.buffer);
    }
    case "float16": {
      const src = new Uint16Array(buffer);
      const out = new Float32Array(src.length);
      for (let i = 0; i < src.length; i++) out[i] = halfToFloat(src[i]);
      return out;
    }
    default:
      throw new TypeError(`Not a float type: ${from}`);
  }
}

/** float32 → float16 bits, as the view WebNN expects for float16 operands. */
export function toFloat16(src: Float32Array): ArrayBufferView {
  if (hasFloat16Array) return new (globalThis as unknown as { Float16Array: Float32ArrayConstructor }).Float16Array(src);
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = floatToHalf(src[i]);
  return out;
}

function typedView(buffer: ArrayBuffer, type: MLOperandDataType): ArrayBufferView {
  switch (type) {
    case "float32":
      return new Float32Array(buffer);
    case "float16":
      return hasFloat16Array
        ? new (globalThis as unknown as { Float16Array: Float32ArrayConstructor }).Float16Array(buffer)
        : new Uint16Array(buffer);
    case "int32":
      return new Int32Array(buffer);
    case "int64":
      return new BigInt64Array(buffer);
    default:
      return new Uint8Array(buffer);
  }
}

function alignedCopy(bytes: Uint8Array): ArrayBuffer {
  return bytes.slice().buffer as ArrayBuffer;
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

export function floatToHalf(value: number): number {
  f32[0] = value;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  exp = exp - 127 + 15;
  if (exp >= 0x1f) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    const rem = mant & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    let half = mant >>> shift;
    if (rem > halfway || (rem === halfway && half & 1)) half++;
    return sign | half;
  }
  let half = sign | (exp << 10) | (mant >>> 13);
  const rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && half & 1)) half++;
  return half;
}

export function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (mant / 1024);
  if (exp === 0x1f) return mant ? NaN : sign * Infinity;
  return sign * 2 ** (exp - 15) * (1 + mant / 1024);
}

/** Typed array holding `values` in WebNN `type` (float16 as Float16Array or uint16 bits). */
export function typedArray(type: MLOperandDataType, values: ArrayLike<number>): ArrayBufferView {
  switch (type) {
    case "float32":
      return Float32Array.from(values);
    case "float16":
      return toFloat16(Float32Array.from(values));
    case "int32":
      return Int32Array.from(values);
    default:
      throw new TypeError(`Unsupported constant type ${type}`);
  }
}

/** Read a WebNN tensor buffer of `type` as float32. */
export function toFloat32Array(buffer: ArrayBuffer, type: MLOperandDataType): Float32Array {
  if (type === "float32") return new Float32Array(buffer);
  if (type === "float16") return toFloat32(buffer, "float16");
  throw new TypeError(`Not a float type: ${type}`);
}
