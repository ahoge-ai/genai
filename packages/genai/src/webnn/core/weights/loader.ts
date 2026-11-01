import type { BuildEnv, Component } from "../component";
import { throwIfAborted, yieldToEventLoop } from "../runtime/scheduling";
import { convert } from "./convert";
import type { NameScheme } from "./naming";
import type { TensorEntry } from "./readers/types";

export interface BuiltComponent {
  graph: MLGraph;
  env: BuildEnv;
}

export interface LoadProgress {
  stage: "read" | "convert" | "build";
  done: number;
  total: number;
}

/**
 * Build one component: stream each manifest tensor from disk, convert it to the compute type, and
 * hand it to the builder as a constant. At most one tensor's bytes are held in JS at a time.
 */
export async function buildComponent(
  context: MLContext,
  component: Component,
  tensors: Map<string, TensorEntry>,
  scheme: NameScheme | undefined,
  env: BuildEnv,
  options: { signal?: AbortSignal; onProgress?: (p: LoadProgress) => void } = {},
): Promise<BuiltComponent> {
  const builder = new MLGraphBuilder(context);
  const names = Object.keys(component.weights);
  const total = names.reduce((sum, n) => sum + (tensors.get(n)?.length ?? 0), 0);
  let done = 0;
  const constants = new Map<string, MLOperand>();

  for (const name of names) {
    throwIfAborted(options.signal);
    const entry = tensors.get(name)!;
    const bytes = await entry.source.read(entry.offset, entry.length, options.signal);
    const shape = scheme?.transform ? scheme.transform(name, entry).shape : entry.shape;
    const isFloat = entry.dataType.startsWith("float") || entry.dataType === "bfloat16";
    const target = isFloat ? env.computeType : component.weights[name].dataType;
    const { data } = convert(bytes, entry.dataType, target);
    constants.set(name, builder.constant({ dataType: target, shape }, data));
    done += entry.length;
    options.onProgress?.({ stage: "read", done, total });
    await yieldToEventLoop();
  }

  const inputs: Record<string, MLOperand> = {};
  for (const [name, spec] of Object.entries(component.inputs(env))) {
    inputs[name] = builder.input(name, { dataType: spec.dataType, shape: spec.shape });
  }
  const w = (name: string) => {
    const operand = constants.get(name);
    if (!operand) throw new Error(`${component.id}: weight "${name}" is not in the manifest`);
    return operand;
  };
  options.onProgress?.({ stage: "build", done: 0, total: 1 });
  const outputs = component.build(builder, inputs, w, env);
  const graph = await builder.build(outputs);
  options.onProgress?.({ stage: "build", done: 1, total: 1 });
  return { graph, env };
}
