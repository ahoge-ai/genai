import type { Scheduler } from "./types";
import { scaleBySigma, sigmaSchedule } from "./math";

export const eulerAncestral: Scheduler = {
  id: "euler_a",
  label: "Euler Ancestral",
  description: "Euler with fresh noise each step; more varied, does not converge with more steps.",
  supports: { predictionType: ["epsilon"] },
  create(config, steps) {
    const { timesteps, sigmas } = sigmaSchedule(config, steps);
    return {
      timesteps,
      initNoiseSigma: Math.sqrt(sigmas[0] ** 2 + 1),
      scaleInput: (sample, i) => scaleBySigma(sample, sigmas[i]),
      step(eps, i, sample, rng) {
        const sigma = sigmas[i];
        const next = sigmas[i + 1];
        const up = Math.sqrt((next ** 2 * (sigma ** 2 - next ** 2)) / sigma ** 2);
        const down = Math.sqrt(next ** 2 - up ** 2);
        const dt = down - sigma;
        return sample.map((x, j) => x + eps[j] * dt + (up > 0 ? rng.normal() * up : 0));
      },
    };
  },
};
