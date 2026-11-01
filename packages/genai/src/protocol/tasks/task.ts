import { z } from "zod";
import type { JsonSchema } from "../image-host";

export interface TaskContract<In extends z.ZodRawShape = z.ZodRawShape, Out extends z.ZodRawShape = z.ZodRawShape> {
  id: string;
  input: z.ZodObject<In>;
  output: z.ZodObject<Out>;
}

export function defineTask<In extends z.ZodRawShape, Out extends z.ZodRawShape>(
  id: string,
  schemas: { input: z.ZodObject<In>; output: z.ZodObject<Out> },
): TaskContract<In, Out> {
  return { id, ...schemas };
}

type NoOverlap<E, Base> = E & { [K in keyof Base]?: never };

/**
 * Build an action input schema from a task's base input: `restrict` narrows base fields (each must
 * accept a subset of the base field's values); `extend` adds new fields (base keys rejected).
 */
export function implementTask<
  In extends z.ZodRawShape,
  R extends { [K in keyof In]?: z.ZodType },
  E extends z.ZodRawShape,
>(
  task: TaskContract<In>,
  parts: { restrict?: R; extend?: NoOverlap<E, In> },
): z.ZodObject<Omit<In, keyof R> & R & E> {
  const base = task.input.shape as z.ZodRawShape;
  const restrict = (parts.restrict ?? {}) as z.ZodRawShape;
  const extend = (parts.extend ?? {}) as z.ZodRawShape;

  for (const key of Object.keys(extend)) {
    if (key in base) {
      throw new TypeError(`Task "${task.id}": extend key "${key}" collides with a base field; use restrict`);
    }
  }
  for (const [key, field] of Object.entries(restrict)) {
    const baseField = base[key] as z.ZodType | undefined;
    if (!baseField) throw new TypeError(`Task "${task.id}": restrict key "${key}" is not a base field`);
    for (const value of representativeValues(field as z.ZodType)) {
      if (!baseField.safeParse(value).success) {
        throw new TypeError(
          `Task "${task.id}": restricted field "${key}" accepts ${JSON.stringify(value)}, which the base field rejects`,
        );
      }
    }
  }
  return task.input.extend({ ...restrict, ...extend }) as never;
}

/** Values a narrowed field accepts at its boundaries; each must be valid for the base field. */
function representativeValues(field: z.ZodType): unknown[] {
  const values: unknown[] = [];
  let inner: z.ZodType = field;
  while (inner instanceof z.ZodDefault || inner instanceof z.ZodOptional) {
    if (inner instanceof z.ZodDefault) values.push(inner.def.defaultValue);
    inner = inner.unwrap() as z.ZodType;
  }
  if (inner instanceof z.ZodLiteral) values.push(...inner.values);
  else if (inner instanceof z.ZodEnum) values.push(...inner.options);
  else if (inner instanceof z.ZodNumber) {
    if (Number.isFinite(inner.minValue)) values.push(inner.minValue);
    if (Number.isFinite(inner.maxValue)) values.push(inner.maxValue);
  }
  return values;
}

/** Export a schema as JSON Schema; binary fields become base64 strings. */
export function toActionSchema(schema: z.ZodType): JsonSchema {
  return z.toJSONSchema(schema, {
    unrepresentable: "any",
    io: "input",
    override: (ctx) => {
      if (ctx.zodSchema instanceof z.ZodCustom && ctx.zodSchema.meta()?.binary) {
        ctx.jsonSchema.type = "string";
        ctx.jsonSchema.contentEncoding = "base64";
        delete ctx.jsonSchema.binary;
      }
    },
  }) as JsonSchema;
}

/** Binary payload field (`Uint8Array` in-process, base64 over JSON). */
export function bytes() {
  return z.instanceof(Uint8Array).meta({ binary: true });
}
