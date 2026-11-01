import { defineComponent } from "../../../src/webnn/core/component";
import { resolveCoverage } from "../../../src/webnn/core/weights/coverage";
import { prefixScheme } from "../../../src/webnn/core/weights/naming";
import { indexSources } from "../../../src/webnn/core/weights/readers";
import { fakeFile, makeSafetensors } from "../../helpers/fs-handles";

const component = defineComponent({
  id: "vae",
  label: "VAE",
  inputs: () => ({}),
  outputs: () => ({}),
  weights: {
    "conv.weight": { dataType: "float32", shape: [4, 4] },
    "conv.bias": { dataType: "float32", shape: [4] },
  },
  mapping: [prefixScheme("single", "first_stage_model."), prefixScheme("bare", "")],
  downloads: [{ id: "hf", label: "HF", files: [] }],
  ops: [],
  shapeDependent: false,
  build: () => ({}),
});

const file = (name: string, tensors: Parameters<typeof makeSafetensors>[0]) => ({
  kind: "handle" as const,
  handle: fakeFile(name, makeSafetensors(tensors)),
});

describe("resolveCoverage", () => {
  it("locates a component when every tensor is present", async () => {
    const index = await indexSources(
      [
        file("model.safetensors", {
          "first_stage_model.conv.weight": { dtype: "F16", shape: [4, 4] },
          "first_stage_model.conv.bias": { dtype: "F16", shape: [4] },
          "unrelated.weight": { dtype: "F16", shape: [1] },
        }),
      ],
      "image",
    );
    const { status, tensors } = resolveCoverage(component, index);
    expect(status).toMatchObject({ status: "located", location: { scheme: "single" } });
    expect(tensors?.size).toBe(2);
  });

  it("reports mismatches with missing and mis-shaped tensors", async () => {
    const index = await indexSources(
      [file("m.safetensors", { "first_stage_model.conv.weight": { dtype: "F16", shape: [4, 3] } })],
      "image",
    );
    expect(resolveCoverage(component, index).status).toMatchObject({
      status: "mismatch",
      missing: ["conv.bias"],
      mismatched: [{ name: "conv.weight", expected: { shape: [4, 4] }, actual: { shape: [4, 3] } }],
    });
  });

  it("reports conflicts when two sources supply the component", async () => {
    const index = await indexSources(
      [
        file("a.safetensors", { "first_stage_model.conv.weight": { dtype: "F16", shape: [4, 4] } }),
        file("b.safetensors", { "first_stage_model.conv.bias": { dtype: "F16", shape: [4] } }),
      ],
      "image",
    );
    const { status } = resolveCoverage(component, index);
    expect(status.status).toBe("conflict");
  });

  it("reports missing components with their downloads", async () => {
    const index = await indexSources([file("x.safetensors", { "other.weight": { dtype: "F16", shape: [1] } })], "image");
    expect(resolveCoverage(component, index).status).toMatchObject({ status: "missing", downloads: [{ id: "hf" }] });
  });
});
