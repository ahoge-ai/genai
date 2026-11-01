// Minimal WebNN declarations covering only what the browser host uses.
// https://www.w3.org/TR/webnn/

type MLOperandDataType = "float32" | "float16" | "int32" | "uint32" | "int64" | "uint64" | "int8" | "uint8";

interface MLOperandDescriptor {
  dataType: MLOperandDataType;
  shape: readonly number[];
}

interface MLTensorDescriptor extends MLOperandDescriptor {
  readable?: boolean;
  writable?: boolean;
  constant?: boolean;
}

interface MLOperand {
  readonly dataType: MLOperandDataType;
  readonly shape: readonly number[];
}

interface MLTensor {
  readonly dataType: MLOperandDataType;
  readonly shape: readonly number[];
  readonly readable: boolean;
  readonly writable: boolean;
  destroy(): void;
}

type MLNamedOperands = Record<string, MLOperand>;
type MLNamedTensors = Record<string, MLTensor>;

interface MLGraph {
  destroy(): void;
}

interface MLDataTypeLimits {
  dataTypes: MLOperandDataType[];
}

interface MLOpSupportLimits {
  preferredInputLayout?: "nchw" | "nhwc";
  input?: MLDataTypeLimits;
  constant?: MLDataTypeLimits;
  output?: MLDataTypeLimits;
  [op: string]: unknown;
}

interface MLContext {
  opSupportLimits(): MLOpSupportLimits;
  createTensor(descriptor: MLTensorDescriptor): Promise<MLTensor>;
  createConstantTensor?(descriptor: MLOperandDescriptor, data: ArrayBufferView): Promise<MLTensor>;
  writeTensor(tensor: MLTensor, data: ArrayBufferView | ArrayBuffer): void;
  readTensor(tensor: MLTensor): Promise<ArrayBuffer>;
  dispatch(graph: MLGraph, inputs: MLNamedTensors, outputs: MLNamedTensors): void;
  destroy(): void;
}

interface MLContextOptions {
  powerPreference?: "default" | "high-performance" | "low-power";
}

interface ML {
  createContext(options?: MLContextOptions): Promise<MLContext>;
}

interface MLConv2dOptions {
  padding?: readonly number[];
  strides?: readonly number[];
  dilations?: readonly number[];
  groups?: number;
  inputLayout?: "nchw" | "nhwc";
  filterLayout?: "oihw" | "hwio" | "ohwi" | "ihwo";
  bias?: MLOperand;
}

interface MLLayerNormalizationOptions {
  scale?: MLOperand;
  bias?: MLOperand;
  axes?: readonly number[];
  epsilon?: number;
}

interface MLResample2dOptions {
  mode?: "nearest-neighbor" | "linear";
  scales?: readonly number[];
  sizes?: readonly number[];
  axes?: readonly number[];
}

interface MLReduceOptions {
  axes?: readonly number[];
  keepDimensions?: boolean;
}

interface MLGraphBuilder {
  input(name: string, descriptor: MLOperandDescriptor): MLOperand;
  constant(descriptor: MLOperandDescriptor, buffer: ArrayBufferView): MLOperand;
  constant(tensor: MLTensor): MLOperand;
  build(outputs: MLNamedOperands): Promise<MLGraph>;

  add(a: MLOperand, b: MLOperand): MLOperand;
  sub(a: MLOperand, b: MLOperand): MLOperand;
  mul(a: MLOperand, b: MLOperand): MLOperand;
  div(a: MLOperand, b: MLOperand): MLOperand;
  matmul(a: MLOperand, b: MLOperand): MLOperand;
  conv2d(input: MLOperand, filter: MLOperand, options?: MLConv2dOptions): MLOperand;
  reshape(input: MLOperand, newShape: readonly number[]): MLOperand;
  transpose(input: MLOperand, options?: { permutation?: readonly number[] }): MLOperand;
  concat(inputs: MLOperand[], axis: number): MLOperand;
  slice(input: MLOperand, starts: readonly number[], sizes: readonly number[]): MLOperand;
  split(input: MLOperand, splits: number | readonly number[], options?: { axis?: number }): MLOperand[];
  gather(input: MLOperand, indices: MLOperand, options?: { axis?: number }): MLOperand;
  softmax(input: MLOperand, axis: number): MLOperand;
  sigmoid(input: MLOperand): MLOperand;
  gelu(input: MLOperand): MLOperand;
  sin(input: MLOperand): MLOperand;
  cos(input: MLOperand): MLOperand;
  cast(input: MLOperand, type: MLOperandDataType): MLOperand;
  layerNormalization(input: MLOperand, options?: MLLayerNormalizationOptions): MLOperand;
  resample2d(input: MLOperand, options?: MLResample2dOptions): MLOperand;
  reduceMean(input: MLOperand, options?: MLReduceOptions): MLOperand;
}

declare var MLGraphBuilder: {
  prototype: MLGraphBuilder;
  new (context: MLContext): MLGraphBuilder;
};

interface Navigator {
  readonly ml?: ML;
}

interface WorkerNavigator {
  readonly ml?: ML;
}
