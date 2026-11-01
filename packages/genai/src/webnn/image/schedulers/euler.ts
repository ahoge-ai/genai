import type { Scheduler } from "./types";
import { scaleBySigma, sigmaSchedule } from "./math";

export const euler: Scheduler = {
  id: "euler",
  label: "Euler",
  description: "Deterministic first-order sampler; reliable at 20–30 steps.",
  supports: { predictionType: ["epsilon"] },
  create(config, steps) {
    const { timesteps, sigmas } = sigmaSchedule(config, steps);
    return {
      timesteps,
      initNoiseSigma: Math.sqrt(sigmas[0] ** 2 + 1),
      scaleInput: (sample, i) => scaleBySigma(sample, sigmas[i]),
      step(eps, i, sample) {
        const dt = sigmas[i + 1] - sigmas[i];
        return sample.map((x, j) => x + eps[j] * dt);
      },
    };
  },
};
