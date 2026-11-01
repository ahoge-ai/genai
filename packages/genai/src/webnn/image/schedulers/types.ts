import type { CatalogEntry } from "../../../protocol";
import type { Rng } from "../../core/runtime/rng";

export interface NoiseScheduleConfig {
  trainSteps: number;
  betaStart: number;
  betaEnd: number;
  betaSchedule: "scaled_linear" | "linear";
}

export const sdNoiseSchedule: NoiseScheduleConfig = {
  trainSteps: 1000,
  betaStart: 0.00085,
  betaEnd: 0.012,
  betaSchedule: "scaled_linear",
};

export interface SchedulerInstance {
  /** Timestep values passed to the denoising model, one per step. */
  timesteps: Float32Array;
  initNoiseSigma: number;
  scaleInput(sample: Float32Array, i: number): Float32Array;
  step(modelOutput: Float32Array, i: number, sample: Float32Array, rng: Rng): Float32Array;
}

export interface Scheduler extends CatalogEntry {
  description: string;
  supports: { predictionType: ("epsilon" | "v_prediction" | "flow")[] };
  create(config: NoiseScheduleConfig, steps: number): SchedulerInstance;
}

