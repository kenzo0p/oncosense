# LungRisk dashboard (`web/`)

A Next.js dashboard for the lungrisk API (`api/` in this repository, its `/api/...`
endpoints). Research decision-support prototype, not for clinical use.

## Run

```bash
npm ci
cp .env.example .env.local   # NEXT_PUBLIC_API_URL, default http://localhost:8000
npm run dev                  # http://localhost:3000
```

The API must be running (`make api`, or `make demo-api` for the synthetic demo) and must
allow this origin (`LUNGRISK_CORS_ORIGINS`, default `http://localhost:3000`).

## Scripts

| Script                            |                                                                                                          |
| --------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `npm run dev` / `build` / `start` | Next.js                                                                                                  |
| `npm run gen:api`                 | regenerate `lib/api/schema.ts` from `http://localhost:8000/openapi.json` (`API_SCHEMA_URL` to change it) |
| `npm run lint`                    | ESLint (Next.js rules; Prettier turns off the stylistic ones)                                            |
| `npm run format` / `format:check` | Prettier (with the Tailwind class sorter)                                                                |
| `npm run typecheck`               | route types + `tsc --noEmit` (strict)                                                                    |
| `npm test`                        | Vitest + Testing Library (jsdom), synthetic values only                                                  |
| `npm run e2e`                     | Playwright (`e2e/`): its own demo API on :8101 and a build on :3101; needs `make demo` first             |

## Layout

```
app/                  routes: / (dashboard), /assessments/new, /assessments/[id], /ct,
                      /patients, /patients/[id], /model, /about (/assess and
                      /performance redirect)
components/assessment/ the multi-step intake form, risk gauge, model comparison
components/shell/     sidebar, top bar, theme toggle, disclaimer and serving-notice banners
components/views/     one client component per page (TanStack Query for the data)
components/charts.tsx Recharts through shadcn/ui's chart container
components/ui/        shadcn/ui components (radix-nova)
lib/api/              schema.ts (generated), client.ts (fetch + ApiError),
                      endpoints.ts (one function per endpoint), queries.ts (query keys)
lib/intake.ts         the assessment form: steps, checks, pack-years, request, labels
lib/ct-form.ts        the CT upload form
```

## Notes

- Next.js 16 with Cache Components: anything reading the URL (`useSearchParams`,
  `params`) sits inside a `<Suspense>` boundary. The bundled docs are in
  `node_modules/next/dist/docs/` (see `AGENTS.md`).
- All data is fetched in the browser from the API; errors are `ApiError` with the
  API's `{detail, code, errors}`. Never log request values or file names.
- Colours: one accent (blue); risk bands green / amber / red, always with their label,
  an icon of their own shape and the probability. Band cut-offs come from the API with
  their cited source; without them assessments show "No band". Chart colours were
  checked for colour-vision deficiencies in light and dark mode.
- Explanation text comes from the API ("associated with higher predicted risk", never a
  cause). SHAP bars: red is associated with higher predicted risk, blue with lower.
- New assessment (`/assessments/new`) asks for the Stage 1 schema fields
  (`lungrisk/clinical/features.py`) in three steps and sends only those the served model
  (or PLCOm2012) takes; a served model with other inputs gets a fourth step. The age range
  40-90 is a form check from the dashboard's specification; the served run's own ranges
  are checked by the API. The result page (`/assessments/[id]`) reads
  `GET /api/assessments/{id}`: the assessment as the API answered it, SHAP values and
  band cut-offs included.
- The risk gauge sweeps in on load, except with `prefers-reduced-motion`.
- The assessment result page prints (or saves as PDF) without the sidebar, top bar or
  buttons, always in light colours, disclaimer kept (`@media print` in `globals.css`).
- `/model` marks metrics measured on synthetic data (the demo, or a synthetic cohort,
  read from the run's saved config) with a "Pipeline test" badge.
- Docker: `web/Dockerfile` (standalone build; `NEXT_PUBLIC_API_URL` is a build arg) is
  run with the API by `docker-compose.yml` at the repo root (`make docker`).
