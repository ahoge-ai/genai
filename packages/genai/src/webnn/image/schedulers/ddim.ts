import type { Scheduler } from "./types";
import { alphasCumprod } from "./math";

/** DDIM with eta = 0, "leading" timestep spacing and steps_offset 1 (SD1.5 defaults). */
export const ddim: Scheduler = {
  id: "ddim",
  label: "DDIM",
  description: "Deterministic implicit sampler; good quality at low step counts.",
  supports: { predictionType: ["epsilon"] },
  create(config, steps) {
    const ac = alphasCumprod(config);
    const ratio = Math.floor(config.trainSteps / steps);
    const timesteps = new Float32Array(steps);
    for (let i = 0; i < steps; i++) timesteps[i] = (steps - 1 - i) * ratio + 1;
    return {
      timesteps,
      initNoiseSigma: 1,
      scaleInput: (sample) => sample,
      step(eps, i, sample) {
        const t = timesteps[i];
        const prev = t - ratio;
        const aT = ac[t];
        const aPrev = prev >= 0 ? ac[prev] : ac[0];
        const sqrtAT = Math.sqrt(aT);
        const sqrt1mAT = Math.sqrt(1 - aT);
        const sqrtAPrev = Math.sqrt(aPrev);
        const sqrt1mAPrev = Math.sqrt(1 - aPrev);
        return sample.map((x, j) => {
          const x0 = (x - sqrt1mAT * eps[j]) / sqrtAT;
          return sqrtAPrev * x0 + sqrt1mAPrev * eps[j];
        });
      },
    };
  },
};
