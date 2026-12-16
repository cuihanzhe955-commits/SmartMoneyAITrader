import { defineConfig } from "vite";

// A separate, offline desktop bundle. Never write the terminal's dist tree from this target.
export default defineConfig({
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
  publicDir: false,
  build: {
    outDir: "spot-dist",
    emptyOutDir: false,
    lib: {
      entry: "src/spot-desk.tsx",
      formats: ["iife"],
      name: "SmartMoneyDesk",
      fileName: () => "desk.js",
      cssFileName: "desk",
    },
  },
});
