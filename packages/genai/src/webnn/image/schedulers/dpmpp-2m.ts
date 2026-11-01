import type { Scheduler } from "./types";
import { scaleBySigma, sigmaSchedule } from "./math";

/** DPM-Solver++(2M), k-diffusion formulation over the sigma schedule. */
export const dpmpp2m: Scheduler = {
  id: "dpmpp_2m",
  label: "DPM++ 2M",
  description: "Second-order multistep solver; sharp results in 15–25 steps.",
  supports: { predictionType: ["epsilon"] },
  create(config, steps) {
    const { timesteps, sigmas } = sigmaSchedule(config, steps);
    let oldDenoised: Float32Array | undefined;
    return {
      timesteps,
      initNoiseSigma: Math.sqrt(sigmas[0] ** 2 + 1),
      scaleInput: (sample, i) => scaleBySigma(sample, sigmas[i]),
      step(eps, i, sample) {
        const sigma = sigmas[i];
        const next = sigmas[i + 1];
        const denoised = sample.map((x, j) => x - sigma * eps[j]);
        let out: Float32Array;
        if (next === 0) {
          out = denoised;
        } else {
          const t = -Math.log(sigma);
          const tNext = -Math.log(next);
          const h = tNext - t;
          const decay = -Math.expm1(-h);
          let d = denoised;
          if (oldDenoised && i > 0) {
            const r = (t + Math.log(sigmas[i - 1])) / h;
            const prev = oldDenoised;
            d = denoised.map((v, j) => (1 + 1 / (2 * r)) * v - (1 / (2 * r)) * prev[j]);
          }
          out = sample.map((x, j) => (next / sigma) * x + decay * d[j]);
        }
        oldDenoised = denoised;
        return out;
      },
    };
  },
};
