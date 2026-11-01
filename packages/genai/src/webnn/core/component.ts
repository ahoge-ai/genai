import type { DownloadOption } from "../../protocol";
import type { NameScheme } from "./weights/naming";

export type TensorSpec = { dataType: MLOperandDataType; shape: readonly number[] };

export interface BuildEnv {
  shape: { width: number; height: number; frames?: number };
  /** Resolved precision for this component. */
  computeType: MLOperandDataType;
}

export interface PrecisionPrefs {
  prefer?: MLOperandDataType[];
  require?: MLOperandDataType[];
  reason?: string;
}

/** A WebNN graph defined in code, with the weights it needs and how checkpoint names map to them. */
export interface Component<I extends string = string, O extends string = string> {
  id: string;
  label: string;
  inputs(env: BuildEnv): Record<I, TensorSpec>;
  outputs(env: BuildEnv): Record<O, TensorSpec>;
  /** Canonical weight name → spec. The dtype here is nominal; precision is resolved at load. */
  weights: Record<string, TensorSpec>;
  mapping: NameScheme[];
  downloads?: DownloadOption[];
  /** WebNN ops the graph uses, for capability and precision checks. */
  ops: string[];
  shapeDependent: boolean;
  precision?: PrecisionPrefs;
  build(
    builder: MLGraphBuilder,
    inputs: Record<I, MLOperand>,
    w: (name: string) => MLOperand,
    env: BuildEnv,
  ): Record<O, MLOperand>;
}

export function defineComponent<I extends string, O extends string>(component: Component<I, O>): Component<I, O> {
  return component;
}
