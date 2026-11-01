import { HostError } from "../../../protocol";

export function webnnAvailable(): boolean {
  return typeof navigator !== "undefined" && !!navigator.ml && typeof MLGraphBuilder !== "undefined";
}

export async function createContext(): Promise<MLContext> {
  if (!webnnAvailable()) {
    throw new HostError("no-webnn", "This browser does not support WebNN (navigator.ml is unavailable)");
  }
  return navigator.ml!.createContext({ powerPreference: "high-performance" });
}

/** op name → data types supported for its inputs, from `opSupportLimits()`. */
export type OpDataTypes = Record<string, MLOperandDataType[]>;

export function opDataTypes(context: MLContext): OpDataTypes {
  const limits = context.opSupportLimits();
  const result: OpDataTypes = {};
  for (const [op, value] of Object.entries(limits)) {
    if (!value || typeof value !== "object" || op === "input" || op === "constant" || op === "output") continue;
    // Each op entry maps operand names (a, b, input, filter, ...) to { dataTypes }; use the first.
    const operands = Object.values(value as Record<string, unknown>).filter(
      (v): v is MLDataTypeLimits => !!v && typeof v === "object" && Array.isArray((v as MLDataTypeLimits).dataTypes),
    );
    if (operands.length) result[op] = operands[0].dataTypes;
  }
  return result;
}

export function missingOps(ops: readonly string[], supported: OpDataTypes): string[] {
  return ops.filter((op) => !(op in supported));
}
