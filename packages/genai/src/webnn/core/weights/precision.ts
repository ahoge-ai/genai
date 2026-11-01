import { HostError } from "../../../protocol";
import type { Component } from "../component";
import type { OpDataTypes } from "../webnn/context";
import { canConvert } from "./convert";
import type { TensorDataType, TensorEntry } from "./readers/types";

export interface PrecisionPlan {
  computeType: MLOperandDataType;
  conversions: { from: string; to: string; tensors: number }[];
}

const FLOAT_TYPES: MLOperandDataType[] = ["float16", "float32"];
const BYTES: Partial<Record<MLOperandDataType, number>> = { float16: 2, float32: 4 };

/** Float types every op the component uses supports, intersected with its hard requirement. */
export function supportedFloatTypes(component: Component, ops: OpDataTypes): MLOperandDataType[] {
  return FLOAT_TYPES.filter(
    (t) =>
      component.ops.every((op) => ops[op]?.includes(t)) &&
      (!component.precision?.require || component.precision.require.includes(t)),
  );
}

/**
 * Order: override → pipeline preference → checkpoint's own dtype → smallest; first candidate that
 * the device supports and the weights can be converted to wins.
 */
export function resolvePrecision(
  component: Component,
  entries: TensorEntry[],
  ops: OpDataTypes,
  override?: string,
): PrecisionPlan {
  const supported = supportedFloatTypes(component, ops);
  const sourceTypes = new Set<TensorDataType>(entries.filter((e) => isFloat(e.dataType)).map((e) => e.dataType));
  const own = [...sourceTypes].find((t): t is MLOperandDataType => FLOAT_TYPES.includes(t as MLOperandDataType));
  const order = unique([
    ...(override ? [override as MLOperandDataType] : []),
    ...(component.precision?.prefer ?? []),
    ...(own ? [own] : []),
    ...[...FLOAT_TYPES].sort((a, b) => (BYTES[a] ?? 0) - (BYTES[b] ?? 0)),
  ]);

  for (const candidate of order) {
    if (!supported.includes(candidate)) continue;
    if (![...sourceTypes].every((t) => canConvert(t, candidate))) continue;
    const counts = new Map<string, number>();
    for (const e of entries) {
      if (isFloat(e.dataType) && e.dataType !== candidate) counts.set(e.dataType, (counts.get(e.dataType) ?? 0) + 1);
    }
    return {
      computeType: candidate,
      conversions: [...counts].map(([from, tensors]) => ({ from, to: candidate, tensors })),
    };
  }
  throw new HostError("no-precision", `No supported precision for ${component.label}`, {
    component: component.id,
    tried: order,
    supported,
    sourceTypes: [...sourceTypes],
  });
}

/** Lower-memory alternative to suggest after an out-of-memory failure. */
export function smallerPrecision(current: string, component: Component, ops: OpDataTypes): string | undefined {
  const size = BYTES[current as MLOperandDataType] ?? 0;
  return supportedFloatTypes(component, ops).find((t) => (BYTES[t] ?? 0) < size);
}

function isFloat(t: TensorDataType): boolean {
  return t === "float16" || t === "float32" || t === "bfloat16" || t === "float64";
}

function unique<T>(values: T[]): T[] {
  return [...new Set(values)];
}
