import { z } from "zod";
import type { Scheduler } from "./types";
import { euler } from "./euler";
import { eulerAncestral } from "./euler-ancestral";
import { ddim } from "./ddim";
import { dpmpp2m } from "./dpmpp-2m";

export * from "./types";
export * from "./math";

export const schedulerCatalog: Scheduler[] = [euler, eulerAncestral, ddim, dpmpp2m];

export function getScheduler(id: string): Scheduler {
  const scheduler = schedulerCatalog.find((s) => s.id === id);
  if (!scheduler) throw new TypeError(`Unknown scheduler "${id}"`);
  return scheduler;
}

/** Scheduler choice limited to a pipeline's compatible schedulers, rendered as a catalog dropdown. */
export function schedulerField(p: { compatible: string[]; default: string }) {
  return z
    .enum(p.compatible as [string, ...string[]])
    .default(p.default)
    .meta({ label: "Scheduler", control: "select", catalog: "scheduler", order: 4 });
}
