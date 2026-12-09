"use client"

import { useQuery } from "@tanstack/react-query"
import { CircleCheck, CircleSlash, ExternalLink } from "lucide-react"

import { QueryError, TableSkeleton } from "@/components/states"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { useHydrated } from "@/hooks/use-hydrated"
import { API_URL } from "@/lib/api/client"
import { healthQuery } from "@/lib/api/queries"

const STAGE: Record<string, string> = {
  clinical: "Stage 1: clinical risk model",
  ct: "Stage 2: whole-scan CT model",
  ctnodule: "Stage 2: 3D nodule malignancy model",
  fusion: "Stage 3: fusion of clinical and CT",
}

export function ServedModels() {
  const query = useQuery(healthQuery())
  // The shell fetches the health check too, often before this hydrates.
  const hydrated = useHydrated()
  if (!hydrated || query.isPending) return <TableSkeleton rows={4} columns={3} />
  if (query.isError)
    return (
      <QueryError
        error={query.error}
        title="Could not reach the API"
        onRetry={() => query.refetch()}
      />
    )
  const h = query.data
  return (
    <div className="space-y-4">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Model</TableHead>
            <TableHead>Served</TableHead>
            <TableHead>Run or reason</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {Object.entries(h.models).map(([stage, m]) => (
            <TableRow key={stage}>
              <TableCell className="font-medium">{STAGE[stage] ?? stage}</TableCell>
              <TableCell>
                {m.available ? (
                  <span className="inline-flex items-center gap-1.5">
                    <CircleCheck className="size-4 text-risk-low-ink" aria-hidden /> Yes
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 text-muted-foreground">
                    <CircleSlash className="size-4" aria-hidden /> No
                  </span>
                )}
              </TableCell>
              <TableCell className="max-w-72 truncate text-sm text-muted-foreground">
                {m.run ?? m.reason ?? "—"}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <p className="text-sm text-muted-foreground">
        API {h.version} at <code className="text-xs">{API_URL}</code> ·{" "}
        <a
          href={`${API_URL}/docs`}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1 underline underline-offset-4"
        >
          OpenAPI docs <ExternalLink className="size-3" aria-hidden />
        </a>
      </p>
      {h.notice && (
        <p className="rounded-md bg-muted p-3 text-sm text-muted-foreground">{h.notice}</p>
      )}
      <p className="text-sm">{h.disclaimer}</p>
    </div>
  )
}
