import { z } from "zod";
import { implementTask, toActionSchema, txt2img } from "../../../src/protocol";

const size = z.number().int().multipleOf(64).min(256).max(1024).default(512);

describe("implementTask", () => {
  it("narrows base fields and adds new ones", () => {
    const input = implementTask(txt2img, {
      restrict: { width: size, height: size },
      extend: { scheduler: z.enum(["euler", "ddim"]).default("euler") },
    });
    const parsed = input.parse({ prompt: "fox", seed: 1 });
    expect(parsed).toMatchObject({ width: 512, height: 512, scheduler: "euler", steps: 25 });
    expect(input.safeParse({ prompt: "fox", seed: 1, width: 500 }).success).toBe(false);
  });

  it("rejects extend keys that collide with base fields", () => {
    expect(() =>
      // @ts-expect-error base keys are not allowed in extend
      implementTask(txt2img, { extend: { prompt: z.string() } }),
    ).toThrow(TypeError);
  });

  it("rejects restrictions that widen a base field", () => {
    expect(() => implementTask(txt2img, { restrict: { steps: z.number().int().min(0).max(500) } })).toThrow(
      /restricted field "steps"/,
    );
    expect(() => implementTask(txt2img, { restrict: { steps: z.literal(30) } })).not.toThrow();
  });
});

describe("toActionSchema", () => {
  it("keeps field meta and catalog hints", () => {
    const input = implementTask(txt2img, {
      restrict: { width: size },
      extend: { scheduler: z.enum(["euler"]).default("euler").meta({ control: "select", catalog: "scheduler" }) },
    });
    const schema = toActionSchema(input) as { properties: Record<string, Record<string, unknown>> };
    expect(schema.properties.prompt).toMatchObject({ type: "string", label: "Prompt", control: "textarea" });
    expect(schema.properties.width).toMatchObject({ multipleOf: 64, minimum: 256, maximum: 1024, default: 512 });
    expect(schema.properties.scheduler).toMatchObject({ enum: ["euler"], catalog: "scheduler" });
  });

  it("exports binary output as base64 strings with the output kind", () => {
    const schema = toActionSchema(txt2img.output) as {
      kind: string;
      properties: { image: { properties: { data: Record<string, unknown> } } };
    };
    expect(schema.kind).toBe("image");
    expect(schema.properties.image.properties.data).toMatchObject({ type: "string", contentEncoding: "base64" });
    expect(schema.properties.image.properties.data.binary).toBeUndefined();
  });
});
