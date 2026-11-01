import type { NoiseScheduleConfig } from "./types";

export function alphasCumprod(config: NoiseScheduleConfig): Float64Array {
  const n = config.trainSteps;
  const out = new Float64Array(n);
  let prod = 1;
  for (let i = 0; i < n; i++) {
    const t = n === 1 ? 0 : i / (n - 1);
    const beta =
      config.betaSchedule === "scaled_linear"
        ? (Math.sqrt(config.betaStart) + t * (Math.sqrt(config.betaEnd) - Math.sqrt(config.betaStart))) ** 2
        : config.betaStart + t * (config.betaEnd - config.betaStart);
    prod *= 1 - beta;
    out[i] = prod;
  }
  return out;
}

/** Karras-style sigma schedule over `steps` linspace timesteps, with a trailing 0. */
export function sigmaSchedule(config: NoiseScheduleConfig, steps: number): { timesteps: Float32Array; sigmas: Float64Array } {
  const ac = alphasCumprod(config);
  const full = Array.from(ac, (a) => Math.sqrt((1 - a) / a));
  const n = config.trainSteps;
  const timesteps = new Float32Array(steps);
  const sigmas = new Float64Array(steps + 1);
  for (let i = 0; i < steps; i++) {
    const t = steps === 1 ? n - 1 : (n - 1) * (1 - i / (steps - 1));
    timesteps[i] = t;
    const lo = Math.floor(t);
    const hi = Math.min(lo + 1, n - 1);
    sigmas[i] = full[lo] + (t - lo) * (full[hi] - full[lo]);
  }
  sigmas[steps] = 0;
  return { timesteps, sigmas };
}

export function scaleBySigma(sample: Float32Array, sigma: number): Float32Array {
  const k = 1 / Math.sqrt(sigma * sigma + 1);
  return sample.map((v) => v * k);
}
