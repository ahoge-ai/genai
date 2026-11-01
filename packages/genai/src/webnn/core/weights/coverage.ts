import type { ComponentLocation, ComponentStatus } from "../../../protocol";
import type { Component } from "../component";
import { entriesForScheme, type NameScheme } from "./naming";
import type { SourceIndex, TensorEntry } from "./readers/types";

export interface ResolvedComponent {
  status: ComponentStatus;
  /** canonical name → entry, when located. */
  tensors?: Map<string, TensorEntry>;
  scheme?: NameScheme;
}

/**
 * The first naming scheme matching ≥1 tensor decides: all manifest tensors present with compatible
 * shape → located; else mismatch. Matches from two sources → conflict. None → missing.
 */
export function resolveCoverage(component: Component, index: SourceIndex): ResolvedComponent {
  const { id, label } = component;
  for (const scheme of component.mapping) {
    const matched = new Map<string, TensorEntry>();
    for (const entry of entriesForScheme(scheme, index.entries)) {
      const canonical = scheme.match(entry.name);
      if (canonical !== null && canonical in component.weights) matched.set(canonical, entry);
    }
    if (matched.size === 0) continue;

    const byKey = new Map<string, TensorEntry>();
    for (const entry of matched.values()) byKey.set(entry.location.key, entry);
    if (byKey.size > 1) {
      return {
        status: { id, label, status: "conflict", locations: [...byKey.values()].map((e) => toLocation(e, scheme)) },
      };
    }

    const location = toLocation(matched.values().next().value!, scheme);
    const missing: string[] = [];
    const mismatched: Extract<ComponentStatus, { status: "mismatch" }>["mismatched"] = [];
    for (const [name, spec] of Object.entries(component.weights)) {
      const entry = matched.get(name);
      if (!entry) {
        missing.push(name);
        continue;
      }
      const shape = scheme.transform ? scheme.transform(name, entry).shape : entry.shape;
      if (!sameShape(shape, spec.shape)) {
        mismatched.push({
          name,
          expected: { dataType: spec.dataType, shape: [...spec.shape] },
          actual: { dataType: entry.dataType, shape: entry.shape },
        });
      }
    }
    if (missing.length || mismatched.length) {
      return { status: { id, label, status: "mismatch", location, missing, mismatched } };
    }
    return { status: { id, label, status: "located", location }, tensors: matched, scheme };
  }
  return { status: { id, label, status: "missing", downloads: component.downloads ?? [] } };
}

function toLocation(entry: TensorEntry, scheme: NameScheme): ComponentLocation {
  return { source: entry.location.root, path: entry.location.path, scheme: scheme.id };
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}
