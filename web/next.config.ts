import type { NextConfig } from "next"

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  // The New assessment page moved from /assess (its ?patient= and ?ct_job= are kept).
  async redirects() {
    return [{ source: "/assess", destination: "/assessments/new", permanent: false }]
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
