import { HostError, type FileLocation } from "../../../../protocol";
import type { ByteSource } from "../byte-source";
import type { FileReader, TensorDataType, TensorEntry } from "./types";

const DTYPES: Record<string, TensorDataType> = {
  F16: "float16",
  F32: "float32",
  F64: "float64",
  BF16: "bfloat16",
  I32: "int32",
  I64: "int64",
  U8: "uint8",
  I8: "int8",
};

const MAX_HEADER = 100 * 1024 * 1024;

export async function readSafetensorsHeader(
  source: ByteSource,
  location: FileLocation,
  signal?: AbortSignal,
): Promise<TensorEntry[]> {
  const corrupt = (why: string) => new HostError("corrupt-file", `${source.name}: ${why}`, { file: source.name });
  if (source.size < 8) throw corrupt("file too small");

  const lengthBytes = await source.read(0, 8, signal);
  const headerLength = Number(new DataView(lengthBytes.buffer, lengthBytes.byteOffset, 8).getBigUint64(0, true));
  if (headerLength <= 0 || headerLength > MAX_HEADER || 8 + headerLength > source.size) {
    throw corrupt("invalid header length");
  }

  let header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
  try {
    header = JSON.parse(new TextDecoder().decode(await source.read(8, headerLength, signal)));
  } catch {
    throw corrupt("invalid header JSON");
  }

  const dataStart = 8 + headerLength;
  const entries: TensorEntry[] = [];
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const dataType = DTYPES[info.dtype];
    if (!dataType) throw corrupt(`unsupported dtype ${info.dtype} for ${name}`);
    const [start, end] = info.data_offsets;
    if (!(start >= 0 && end >= start && dataStart + end <= source.size)) {
      throw corrupt(`tensor ${name} lies outside the file`);
    }
    entries.push({
      name,
      dataType,
      shape: info.shape,
      offset: dataStart + start,
      length: end - start,
      source,
      location,
    });
  }
  return entries;
}

export const safetensorsReader: FileReader = {
  kind: "file",
  modality: "image",
  extensions: [".safetensors"],
  open: readSafetensorsHeader,
};
