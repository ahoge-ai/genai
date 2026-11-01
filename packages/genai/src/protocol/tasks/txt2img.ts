import { z } from "zod";
import { bytes, defineTask } from "./task";

export const txt2img = defineTask("txt2img", {
  input: z.object({
    prompt: z.string().min(1).meta({ label: "Prompt", control: "textarea", order: 0 }),
    negativePrompt: z
      .string()
      .default("")
      .meta({ label: "Negative prompt", control: "textarea", order: 1 }),
    width: z.number().int().positive().meta({ label: "Width", control: "slider", order: 2 }),
    height: z.number().int().positive().meta({ label: "Height", control: "slider", order: 3 }),
    steps: z
      .number()
      .int()
      .min(1)
      .max(150)
      .default(25)
      .meta({ label: "Steps", control: "slider", order: 5 }),
    guidanceScale: z
      .number()
      .min(1)
      .max(20)
      .default(7.5)
      .meta({ label: "Guidance", control: "slider", step: 0.5, order: 6 }),
    seed: z
      .number()
      .int()
      .min(0)
      .max(2 ** 32 - 1)
      .meta({ label: "Seed", control: "seed", order: 7 }),
  }),
  output: z
    .object({
      image: z.object({
        mimeType: z.literal("image/png"),
        width: z.number().int(),
        height: z.number().int(),
        data: bytes(),
      }),
    })
    .meta({ kind: "image" }),
});
