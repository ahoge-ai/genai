import * as nn from "../../src/webnn/core/nn";

const hasWebnn = typeof navigator !== "undefined" && !!navigator.ml;

async function run(build: (b: MLGraphBuilder) => MLOperand, outShape: number[]): Promise<Float32Array> {
  const context = await navigator.ml!.createContext();
  const b = new MLGraphBuilder(context);
  const graph = await b.build({ out: build(b) });
  const out = await context.createTensor({ dataType: "float32", shape: outShape, readable: true });
  context.dispatch(graph, {}, { out });
  return new Float32Array(await context.readTensor(out));
}

const c = (b: MLGraphBuilder, values: number[], shape: number[]) => nn.constantOf(b, values, shape, "float32");

describe.skipIf(!hasWebnn)("nn helpers (WebNN)", () => {
  it("linear multiplies by the transposed weight and adds bias", async () => {
    const out = await run((b) => nn.linear(b, c(b, [1, 2], [1, 2]), c(b, [1, 0, 0, 1, 1, 1], [3, 2]), c(b, [0, 0, 1], [3])), [1, 3]);
    expect(Array.from(out)).toEqual([1, 2, 4]);
  });

  it("groupNorm normalizes each group", async () => {
    const out = await run(
      (b) => nn.groupNorm(b, c(b, [1, 3, 10, 30], [1, 2, 2, 1]), 2, c(b, [1, 1], [2]), c(b, [0, 0], [2])),
      [1, 2, 2, 1],
    );
    expect(out[0]).toBeCloseTo(-1, 3);
    expect(out[1]).toBeCloseTo(1, 3);
    expect(out[2]).toBeCloseTo(-1, 3);
  });

  it("silu and quickGelu match their formulas", async () => {
    const silu = await run((b) => nn.silu(b, c(b, [0, 1], [2])), [2]);
    expect(silu[1]).toBeCloseTo(1 / (1 + Math.exp(-1)), 5);
    const qg = await run((b) => nn.quickGelu(b, c(b, [1], [1])), [1]);
    expect(qg[0]).toBeCloseTo(1 / (1 + Math.exp(-1.702)), 5);
  });

  it("attention with identical keys averages values", async () => {
    const out = await run((b) => {
      const q = c(b, [1, 0], [1, 1, 2]);
      const k = c(b, [1, 0, 1, 0], [1, 2, 2]);
      const v = c(b, [2, 4, 6, 8], [1, 2, 2]);
      return nn.attention(b, q, k, v, 1);
    }, [1, 1, 2]);
    expect(Array.from(out)).toEqual([4, 6]);
  });

  it("upsampleNearest2x repeats pixels", async () => {
    const out = await run((b) => nn.upsampleNearest2x(b, c(b, [1, 2, 3, 4], [1, 1, 2, 2])), [1, 1, 4, 4]);
    expect(Array.from(out.slice(0, 4))).toEqual([1, 1, 2, 2]);
  });

  it("timestepEmbedding emits [cos, sin]", async () => {
    const out = await run((b) => nn.timestepEmbedding(b, c(b, [0], [1]), 4), [1, 4]);
    expect(Array.from(out)).toEqual([1, 1, 0, 0]);
  });
});
