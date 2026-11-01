/**
 * JSON wire codec for host protocol values: `Uint8Array` ↔ `{ $bytes: base64 }`. Browser file
 * handles cannot cross a JSON transport, so `handle` sources are rejected.
 */

export class WireError extends TypeError {
  constructor(message: string) {
    super(message);
    this.name = "WireError";
  }
}

export function encodeWire(value: unknown): unknown {
  if (value instanceof Uint8Array) return { $bytes: toBase64(value) };
  if (Array.isArray(value)) return value.map(encodeWire);
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    if (obj.kind === "handle" && "handle" in obj) {
      throw new WireError("handle sources cannot be sent over a JSON transport");
    }
    const out: Record<string, unknown> = {};
    for (const [key, v] of Object.entries(obj)) if (v !== undefined) out[key] = encodeWire(v);
    return out;
  }
  return value;
}

export function decodeWire(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(decodeWire);
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj);
    if (keys.length === 1 && typeof obj.$bytes === "string") return fromBase64(obj.$bytes);
    const out: Record<string, unknown> = {};
    for (const [key, v] of Object.entries(obj)) out[key] = decodeWire(v);
    return out;
  }
  return value;
}

function toBase64(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function fromBase64(text: string): Uint8Array {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}
