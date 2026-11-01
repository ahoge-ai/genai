# Contract: txt2img Task, Schema Meta, and JSON Schema Exposure

Task contracts and meta types live in `@ahoge/genai/protocol` (host-agnostic); the SD1.5 and
fixture sections describe browser-host implementations.

## Schema meta vocabulary

Every field may carry `.meta()` with the following. Hosts export action schemas with
`z.toJSONSchema()`, which places meta keys on the corresponding JSON Schema nodes; gen-ui reads
them from JSON Schema (never zod).

```ts
interface FieldMeta {
  label?: string;
  description?: string;
  control?: "text" | "textarea" | "number" | "slider" | "select" | "seed" | "toggle";
  catalog?: string;                // choice options are entries of a library catalog, e.g.
                                   // "scheduler" → dropdown with catalog labels/descriptions
  step?: number;                   // slider/number increment
  group?: string;                  // visual grouping ("Advanced")
  order?: number;                  // ordering within group
}

interface OutputMeta {
  kind: "image" | "video";         // selects OutputView renderer
}
```

`min`/`max`/`default`/enum options come from the zod schema itself (`z.number().min().max()`,
`.default()`, `z.enum()`), not from meta. `SchemaForm` supports: `z.string`, `z.number`
(int/float), `z.boolean`, `z.enum`, `z.literal`, `.default`, `.optional` — i.e. their JSON Schema
forms (`string`, `number`/`integer` with `minimum`/`maximum`/`multipleOf`, `boolean`, `enum`,
`const`, `default`). Action input schemas MUST stay within this subset; an unsupported node renders
a visible "unsupported field" placeholder. An `enum` with a `catalog` hint renders as a typed
dropdown: values from the enum (only compatible entries), labels/descriptions from
`HostDescription.catalogs[catalog]`.

## Base txt2img contract

```ts
export const txt2img = defineTask("txt2img", {
  input: z.object({
    prompt:         z.string().min(1).meta({ label: "Prompt", control: "textarea", order: 0 }),
    negativePrompt: z.string().default("").meta({ label: "Negative prompt", control: "textarea", order: 1 }),
    width:          z.number().int().positive().meta({ label: "Width", control: "slider" }),
    height:         z.number().int().positive().meta({ label: "Height", control: "slider" }),
    steps:          z.number().int().min(1).max(150).default(25).meta({ label: "Steps", control: "slider" }),
    guidanceScale:  z.number().min(1).max(20).default(7.5).meta({ label: "Guidance", control: "slider", step: 0.5 }),
    seed:           z.number().int().min(0).max(2 ** 32 - 1).meta({ label: "Seed", control: "seed" }),
  }),
  output: z.object({
    image: z.object({
      mimeType: z.literal("image/png"),
      width: z.number().int(),
      height: z.number().int(),
      data: z.instanceof(Uint8Array),      // exported as { type: "string", contentEncoding: "base64" }
    }),
  }).meta({ kind: "image" }),
});
```

## Implementing the contract

```ts
const input = implementTask(txt2img, {
  restrict: sizeFields(pipelineShape),          // narrowing base fields; must be subtypes
  extend: {                                     // new fields only; base keys rejected
    scheduler: schedulerField({ compatible: ["euler", "euler_a", "ddim", "dpmpp_2m"], default: "euler" }),
    // → z.enum([...]).default("euler").meta({ label: "Scheduler", control: "select", catalog: "scheduler" })
  },
});
```

Rules:
- `extend` keys that collide with base keys → `TypeError` at definition and a compile-time
  error.
- `restrict` entries must accept a subset of the base field's values; checked by validating the
  restricted field's representative values (min/max/literal/enum members) against the base field
  at definition time.
- The output schema of an implementing action equals the base output (pipelines MAY add fields
  via `extend` on output in a later revision; not needed now).

## SD1.5 txt2img (FR-024, FR-031)

`restrict`: `sizeFields` from the SD1.5 shape constraint (multiples of 64, 256–1024, default
512). `extend`: `scheduler` (Euler default, Euler Ancestral, DDIM, DPM++ 2M; all
`predictionType: epsilon`). `run`: rebuild shape-dependent components if size changed → tokenize
prompt & negative → text encoder ×2 → concat → seeded noise [1,4,H/8,W/8] × `initNoiseSigma` →
scheduler loop (`scaleInput` → UNet batch 2 → CFG combine in JS → `step`, `progress(i, steps)`)
→ latent / 0.18215 → VAE decoder → clamp/scale to RGBA → `encodePng`. Tensors cross the graph
boundary in the component's compute type; JS math runs in float32.

## test-pattern txt2img (User Story 5)

`restrict`: `sizeFields` with multipleOf 16, 32–128, default 64; `extend`: `pattern` enum (no
scheduler — demonstrates a non-iterative pipeline omitting it). Two tiny WebNN components
(`field`, `colorize`) whose weights live in a few-KB fixture `.safetensors` shipped in the repo
(`tests/fixtures/test-pattern.safetensors`, plus a variant containing only `field` to exercise
`missing` + download from a local dev-server URL). Detection keys on a `test_pattern.` tensor
prefix. Exercises discover → (download) → add → load → generate. A second fixture pipeline
(`test-pattern-alt`) also detecting the same file exercises multiple matches (US4).
