import type { DefaultSource } from "../../protocol";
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
  /** Default sources, tried in order when the imported source lacks this component. */
  sources?: ComponentSource[];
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

/**
 * Where to get a component the imported source lacks. `files` are repo-relative and exact;
 * `scheme` is the naming scheme (or file-component layout) that locates it in the download.
 */
export interface ComponentSource {
  source: DefaultSource;
  files: string[];
  scheme: string;
}

/** Non-graph component made of plain files (e.g. a tokenizer's vocabulary). */
export interface FileComponent<T = unknown> {
  id: string;
  label: string;
  /** Diffusers subfolder, e.g. "tokenizer". */
  folder?: string;
  /** Files relative to the folder; the first complete layout wins. */
  layouts: { id: string; files: string[] }[];
  /** `scheme` = layout id; files relative to the repo root. */
  sources?: ComponentSource[];
  /** Keyed by layout file name. Throwing marks the component as mismatched. */
  parse(files: Record<string, Blob>, layout: string): Promise<T>;
}

export function defineFileComponent<T>(component: FileComponent<T>): FileComponent<T> {
  return component;
}

export type AnyComponent = Component | FileComponent;

export function isFileComponent(component: AnyComponent): component is FileComponent {
  return "layouts" in component;
}
