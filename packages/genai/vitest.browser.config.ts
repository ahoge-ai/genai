import { defineConfig } from "vitest/config";
import { playwright } from "@vitest/browser-playwright";

export default defineConfig({
  test: {
    globals: true,
    include: ["tests/browser/**/*.test.ts"],
    browser: {
      enabled: true,
      headless: true,
      provider: playwright({
        launchOptions: { args: ["--enable-features=WebMachineLearningNeuralNetwork"] },
      }),
      instances: [{ browser: "chromium" }],
    },
  },
});
