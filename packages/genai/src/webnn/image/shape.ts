import { z } from "zod";
import type { Range, ShapeConstraint } from "./pipeline";

function sizeField(range: Range, label: string, order: number) {
  return z
    .number()
    .int()
    .multipleOf(range.multipleOf)
    .min(range.min)
    .max(range.max)
    .default(range.default)
    .meta({ label, control: "slider", step: range.multipleOf, order });
}

/** Width/height schema fields generated from a pipeline's shape constraint. */
export function sizeFields(constraint: ShapeConstraint) {
  return {
    width: sizeField(constraint.width, "Width", 2),
    height: sizeField(constraint.height, "Height", 3),
  };
}
