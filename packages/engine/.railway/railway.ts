// Railway Infrastructure as Code. Replaces railway.toml, which Railway
// deprecated in favor of this file ("Config as Code is deprecated. Use
// Infrastructure as Code (.railway/railway.ts) instead").
import { defineRailway, project, service } from "railway/iac";

export default defineRailway(() => {
  const engine = service("engine", {
    build: {
      dockerfile: "Dockerfile",
      // Gitignore-style, and always rooted at the *repository* root — Railway
      // does not resolve them against the service's Root Directory. Without
      // them every push to main rebuilds the engine, including pushes that
      // only touch AGENTS.md or the dashboard.
      // This file is itself under packages/engine, so it is already covered.
      watchPatterns: ["/packages/engine/**"],
    },
    healthcheck: "/health",
    restartPolicy: "on_failure",
    // Yahoo OAuth token and the captured browser session live here. Run
    // breadcrumbs moved to Postgres (they need a queryable history).
    volumes: [{ path: "/data", persistent: true }],
  });

  return project("lazybot", { resources: [engine] });
});
