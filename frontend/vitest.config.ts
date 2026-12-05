import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Smoke tests for every page, run in a simulated browser (jsdom) against recorded API responses.
export default defineConfig({
  plugins: [react()],
  test: { environment: "jsdom", include: ["src/__tests__/**/*.test.tsx"] },
});
