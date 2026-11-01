import { Rng } from "../../../src/webnn/core/runtime/rng";
import { euler } from "../../../src/webnn/image/schedulers/euler";
import { alphasCumprod, schedulerCatalog, sdNoiseSchedule, sigmaSchedule } from "../../../src/webnn/image/schedulers";

describe("SD noise schedule", () => {
  it("matches diffusers' scaled-linear sigmas", () => {
    const { timesteps, sigmas } = sigmaSchedule(sdNoiseSchedule, 25);
    expect(timesteps[0]).toBe(999);
    expect(timesteps[24]).toBe(0);
    expect(sigmas[0]).toBeCloseTo(14.6146, 3);
    expect(sigmas[24]).toBeCloseTo(0.0292, 3);
    expect(sigmas[25]).toBe(0);
  });
});

describe("euler", () => {
  it("scales input and steps deterministically", () => {
    const s = euler.create(sdNoiseSchedule, 25);
    expect(s.initNoiseSigma).toBeCloseTo(Math.sqrt(14.6146 ** 2 + 1), 2);
    const sample = new Float32Array([1, -1]);
    expect(s.scaleInput(sample, 0)[0]).toBeCloseTo(1 / s.initNoiseSigma, 5);
    const a = s.step(new Float32Array([0.5, 0.5]), 0, sample, new Rng(1));
    const b = s.step(new Float32Array([0.5, 0.5]), 0, sample, new Rng(2));
    expect(Array.from(a)).toEqual(Array.from(b));
  });
});

describe("all schedulers", () => {
  const ac = alphasCumprod(sdNoiseSchedule);
  const alphaAt = (t: number) => {
    const lo = Math.floor(t);
    const hi = Math.min(lo + 1, ac.length - 1);
    return ac[lo] + (t - lo) * (ac[hi] - ac[lo]);
  };

  it.each(schedulerCatalog.map((s) => [s.id, s] as const))("%s denoises to x0 with an exact epsilon oracle", (id, scheduler) => {
    // x0 = 0: sigma-space samples are sigma·eps; DDIM samples are sqrt(1 − ᾱ)·eps.
    const s = scheduler.create(sdNoiseSchedule, 30);
    const rng = new Rng(42);
    let x: Float32Array = rng.fillNormal(new Float32Array(256)).map((v) => v * s.initNoiseSigma);
    for (let i = 0; i < s.timesteps.length; i++) {
      const a = alphaAt(s.timesteps[i]);
      const scale = id === "ddim" ? Math.sqrt(1 - a) : Math.sqrt((1 - a) / a);
      const eps = x.map((v) => v / scale);
      x = s.step(eps, i, x, rng);
    }
    const rms = Math.sqrt(x.reduce((acc, v) => acc + v * v, 0) / x.length);
    expect(rms).toBeLessThan(0.05);
  });
});
