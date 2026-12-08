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

## Layout

```
app/                  routes: / (dashboard), /assess, /ct, /patients, /patients/[id],
                      /performance, /about
components/shell/     sidebar, top bar, theme toggle, disclaimer and serving-notice banners
components/views/     one client component per page (TanStack Query for the data)
components/charts.tsx Recharts through shadcn/ui's chart container
components/ui/        shadcn/ui components (radix-nova)
lib/api/              schema.ts (generated), client.ts (fetch + ApiError),
                      endpoints.ts (one function per endpoint), queries.ts (query keys)
lib/*-form.ts         form schemas (zod) and request building, with tests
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
  cause).
