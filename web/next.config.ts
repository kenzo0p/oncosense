import type { NextConfig } from "next"

const nextConfig: NextConfig = {
  cacheComponents: true,
  // The e2e tests build into their own folder (playwright.config.ts) so they never
  // overwrite the normal build.
  distDir: process.env.NEXT_DIST_DIR || ".next",
  // A self-contained server in .next/standalone, for the Docker image (web/Dockerfile).
  output: "standalone",
  // The New assessment page moved from /assess (its ?patient= and ?ct_job= are kept).
  async redirects() {
    return [
      { source: "/assess", destination: "/assessments/new", permanent: false },
      // Model performance moved to /model.
      { source: "/performance", destination: "/model", permanent: false },
    ]
  },
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
}

export default nextConfig
