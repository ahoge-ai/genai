import type { TensorEntry } from "./readers/types";

/** Maps a checkpoint's tensor names to a component's canonical weight names. */
export interface NameScheme {
  id: string;
  /** Folder sources: only entries in this subfolder group are considered. */
  folder?: string;
  match(tensorName: string): string | null;
  /** Shape the checkpoint tensor takes on once loaded (e.g. 1×1 conv → linear). */
  transform?(canonical: string, entry: TensorEntry): { shape: number[] };
}

/** `prefix + canonical` ↔ `canonical`. */
export function prefixScheme(id: string, prefix: string, options: { folder?: string } = {}): NameScheme {
  return {
    id,
    folder: options.folder,
    match: (name) => (name.startsWith(prefix) ? name.slice(prefix.length) : null),
  };
}

/** Prefix match followed by an ordered list of substring renames. */
export function renameScheme(
  id: string,
  prefix: string,
  renames: [from: string | RegExp, to: string][],
  options: { folder?: string; transform?: NameScheme["transform"] } = {},
): NameScheme {
  return {
    id,
    folder: options.folder,
    transform: options.transform,
    match(name) {
      if (!name.startsWith(prefix)) return null;
      let out = name.slice(prefix.length);
      for (const [from, to] of renames) out = out.replace(from, to);
      return out;
    },
  };
}

/** Entries visible to a scheme: its folder group for folder sources, everything else otherwise. */
export function entriesForScheme(scheme: NameScheme, entries: TensorEntry[]): TensorEntry[] {
  if (!scheme.folder) return entries.filter((e) => e.location.group === undefined);
  return entries.filter((e) => e.location.group === scheme.folder);
}
