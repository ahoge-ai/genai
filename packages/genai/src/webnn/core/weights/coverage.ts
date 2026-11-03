import type { ComponentLocation, ComponentStatus, DefaultSource, FileLocation } from "../../../protocol";
import { joinPath } from "../../roots";
import { isFileComponent, type AnyComponent, type Component, type FileComponent } from "../component";
import { entriesForScheme, type NameScheme } from "./naming";
import type { SourceIndex, TensorEntry } from "./readers/types";

export interface ResolvedComponent {
  status: ComponentStatus;
  /** Graph components, when located: canonical name → entry. */
  tensors?: Map<string, TensorEntry>;
  scheme?: NameScheme;
  /** File components, when located: the parsed value. */
  value?: unknown;
}

/** Host-internal view of `downloads/models/<org>/<repo>/`: checked by path, never scanned. */
export interface Downloads {
  has(source: DefaultSource, files: string[]): Promise<boolean>;
  index(source: DefaultSource, files: string[]): Promise<SourceIndex>;
}

export interface CoverageOptions {
  /** Fall back to default sources already downloaded. */
  downloads?: Downloads;
  /** Only this naming scheme / layout (verifying a configured location). */
  scheme?: string;
  /** File components: folder holding the layout files; default per `defaultFolder`. */
  folder?: string;
}

/**
 * Locate a component in a source (FR-013, FR-014), then in already-downloaded default sources.
 * Graph components: the first naming scheme matching ≥1 tensor decides — all manifest tensors
 * present with compatible shape → located, else mismatch; tensors from two files → conflict.
 * File components: the first complete layout that parses → located.
 */
export async function resolveCoverage(
  component: AnyComponent,
  index: SourceIndex,
  options: CoverageOptions = {},
): Promise<ResolvedComponent> {
  const found = isFileComponent(component)
    ? await resolveFiles(component, index, options.folder ?? defaultFolder(component, index), options.scheme)
    : resolveTensors(component, index, options.scheme);
  if (found || !options.downloads) return found ?? missing(component);

  for (const source of component.sources ?? []) {
    if (!(await options.downloads.has(source.source, source.files))) continue;
    const downloaded = await options.downloads.index(source.source, source.files);
    const resolved = isFileComponent(component)
      ? await resolveFiles(component, downloaded, commonFolder(source.files), source.scheme)
      : resolveTensors(component, downloaded, source.scheme);
    if (resolved?.status.status === "located") return resolved;
  }
  return missing(component);
}

function missing(component: AnyComponent): ResolvedComponent {
  const { id, label } = component;
  return {
    status: {
      id,
      label,
      status: "missing",
      sources: (component.sources ?? []).map(({ source, files }) => ({ source, files })),
    },
  };
}

function resolveTensors(component: Component, index: SourceIndex, only?: string): ResolvedComponent | undefined {
  const { id, label } = component;
  // The scheme matching the most manifest tensors decides (the first on ties). Formats share some
  // names (e.g. `decoder.conv_in` in LDM and diffusers VAE files), so "first with any match" would
  // let a lone shared name pick the wrong scheme.
  let best: { scheme: NameScheme; matched: Map<string, TensorEntry> } | undefined;
  for (const scheme of component.mapping) {
    if (only && scheme.id !== only) continue;
    const matched = new Map<string, TensorEntry>();
    for (const entry of entriesForScheme(scheme, index.entries)) {
      const canonical = scheme.match(entry.name);
      if (canonical !== null && canonical in component.weights) matched.set(canonical, entry);
    }
    if (matched.size > (best?.matched.size ?? 0)) best = { scheme, matched };
  }
  if (!best) return undefined;
  const { scheme, matched } = best;
  const byFile = new Map<string, TensorEntry>();
  for (const entry of matched.values()) byFile.set(JSON.stringify(entry.location), entry);
  if (byFile.size > 1) {
    return {
      status: {
        id,
        label,
        status: "conflict",
        locations: [...byFile.values()].map((e) => ({ location: e.location, scheme: scheme.id })),
      },
    };
  }

  const first = matched.values().next().value!;
  const location: ComponentLocation = {
    // Folder schemes locate the folder holding the tensors (e.g. `unet/`), single files the file.
    location: scheme.folder ? parentOf(first.location) : first.location,
    scheme: scheme.id,
  };
  const missingNames: string[] = [];
  const mismatched: Extract<ComponentStatus, { status: "mismatch" }>["mismatched"] = [];
  for (const [name, spec] of Object.entries(component.weights)) {
    const entry = matched.get(name);
    if (!entry) {
      missingNames.push(name);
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
  if (missingNames.length || mismatched.length) {
    return { status: { id, label, status: "mismatch", location, missing: missingNames, mismatched } };
  }
  return { status: { id, label, status: "located", location }, tensors: matched, scheme };
}

async function resolveFiles(
  component: FileComponent,
  index: SourceIndex,
  folder: string,
  only?: string,
): Promise<ResolvedComponent | undefined> {
  const { id, label } = component;
  const available = new Set(index.files);
  const location = (scheme: string): ComponentLocation => ({ location: index.locate(folder), scheme });
  let partial: { layout: string; missing: string[] } | undefined;

  for (const layout of component.layouts) {
    if (only && layout.id !== only) continue;
    const paths = layout.files.map((f) => joinPath(folder, f));
    const absent = layout.files.filter((_, i) => !available.has(paths[i]));
    if (absent.length === layout.files.length) continue;
    if (absent.length) {
      partial ??= { layout: layout.id, missing: absent };
      continue;
    }
    const blobs: Record<string, Blob> = {};
    for (const [i, file] of layout.files.entries()) {
      const blob = await index.readFile(paths[i]);
      if (!blob) return fileMismatch(component, location(layout.id), [file], `${file} could not be read`);
      blobs[file] = blob;
    }
    try {
      const value = await component.parse(blobs, layout.id);
      return { status: { id, label, status: "located", location: location(layout.id) }, value };
    } catch (err) {
      return fileMismatch(component, location(layout.id), [], `${label} could not be parsed: ${(err as Error).message}`);
    }
  }
  if (partial) {
    return fileMismatch(component, location(partial.layout), partial.missing, `Incomplete ${partial.layout} layout`);
  }
  return undefined;
}

function fileMismatch(component: FileComponent, location: ComponentLocation, missingFiles: string[], reason: string): ResolvedComponent {
  const { id, label } = component;
  return { status: { id, label, status: "mismatch", location, missing: missingFiles, mismatched: [], reason } };
}

/** Diffusers folders keep file components in their subfolder; any other source holds them at its root. */
function defaultFolder(component: FileComponent, index: SourceIndex): string {
  return index.folders.length ? (component.folder ?? "") : "";
}

function parentOf(location: FileLocation): FileLocation {
  return { ...location, path: location.path.split("/").slice(0, -1).join("/") };
}

/** Longest common directory of repo-relative files ("" when they are at the root). */
export function commonFolder(files: string[]): string {
  const dirs = files.map((f) => f.split("/").slice(0, -1));
  if (!dirs.length) return "";
  const out: string[] = [];
  for (let i = 0; dirs.every((d) => i < d.length && d[i] === dirs[0][i]); i++) out.push(dirs[0][i]);
  return out.join("/");
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}
