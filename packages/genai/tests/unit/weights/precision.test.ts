import { defineComponent } from "../../../src/webnn/core/component";
import { convert, floatToHalf, halfToFloat } from "../../../src/webnn/core/weights/convert";
import { resolvePrecision } from "../../../src/webnn/core/weights/precision";
import type { TensorEntry } from "../../../src/webnn/core/weights/readers";

const make = (precision?: Parameters<typeof defineComponent>[0]["precision"]) =>
  defineComponent({
    id: "unet",
    label: "UNet",
    inputs: () => ({}),
    outputs: () => ({}),
    weights: {},
    mapping: [],
    ops: ["conv2d", "matmul"],
    shapeDependent: true,
    precision,
    build: () => ({}),
  });

const entries = (dataType: TensorEntry["dataType"]) => [{ dataType } as TensorEntry, { dataType } as TensorEntry];
const both = { conv2d: ["float16", "float32"], matmul: ["float16", "float32"] } as Record<string, MLOperandDataType[]>;
const f32Only = { conv2d: ["float32"], matmul: ["float32"] } as Record<string, MLOperandDataType[]>;

describe("resolvePrecision", () => {
  it("prefers the pipeline preference when supported", () => {
    const plan = resolvePrecision(make({ prefer: ["float16"] }), entries("float32"), both);
    expect(plan).toEqual({ computeType: "float16", conversions: [{ from: "float32", to: "float16", tensors: 2 }] });
  });

  it("falls back to float32 on devices without float16", () => {
    const plan = resolvePrecision(make({ prefer: ["float16"] }), entries("float16"), f32Only);
    expect(plan.computeType).toBe("float32");
  });

  it("uses the checkpoint's own type without a preference", () => {
    expect(resolvePrecision(make(), entries("float32"), both)).toEqual({ computeType: "float32", conversions: [] });
  });

  it("honours overrides and hard requirements", () => {
    expect(resolvePrecision(make({ prefer: ["float16"] }), entries("float16"), both, "float32").computeType).toBe(
      "float32",
    );
    expect(() => resolvePrecision(make({ require: ["float16"] }), entries("float16"), f32Only)).toThrow(
      expect.objectContaining({ code: "no-precision" }),
    );
  });

  it("fails when an op is unsupported for every type", () => {
    expect(() => resolvePrecision(make(), entries("float16"), { conv2d: ["float16"] })).toThrow(
      expect.objectContaining({ code: "no-precision" }),
    );
  });
});

describe("convert", () => {
  it("round-trips half precision", () => {
    for (const v of [0, 1, -2.5, 0.1, 65504, 6e-5]) expect(halfToFloat(floatToHalf(v))).toBeCloseTo(v, 2);
  });

  it("clamps out-of-range values when narrowing", () => {
    const src = new Float32Array([1, 1e6, -1e6]);
    const { overflows } = convert(new Uint8Array(src.buffer), "float32", "float16");
    expect(overflows).toBe(2);
  });

  it("widens bfloat16 to float32", () => {
    const bf16 = new Uint16Array([0x3f80, 0xc000]); // 1, -2
    const { data } = convert(new Uint8Array(bf16.buffer), "bfloat16", "float32");
    expect(Array.from(data as Float32Array)).toEqual([1, -2]);
  });
});
