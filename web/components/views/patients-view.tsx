"use client"

import { useQuery } from "@tanstack/react-query"
import { ChevronLeft, ChevronRight, ClipboardPlus } from "lucide-react"
import Link from "next/link"
import { useState } from "react"

import { RiskBadge } from "@/components/risk-badge"
import { EmptyState, QueryError, TableSkeleton } from "@/components/states"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { patientsQuery } from "@/lib/api/queries"
import { formatDate, formatDateTime, formatSex } from "@/lib/format"
import { cn } from "@/lib/utils"

const PAGE_SIZE = 20

export function PatientsView() {
  const [page, setPage] = useState(0)
  const query = useQuery(patientsQuery({ limit: PAGE_SIZE, offset: page * PAGE_SIZE }))

  if (query.isPending) {
    return (
      <Card>
        <CardContent>
          <TableSkeleton rows={8} columns={6} />
        </CardContent>
      </Card>
    )
  }
  if (query.isError) {
    return (
      <QueryError
        error={query.error}
        title="Could not load patients"
        onRetry={() => query.refetch()}
      />
    )
  }
  const { items, total } = query.data
  if (total === 0) {
    return (
      <EmptyState
        icon={ClipboardPlus}
        title="No patients yet"
        description="A patient is added the first time they are assessed or a CT scan is uploaded under their code."
        action={{ label: "New assessment", href: "/assessments/new", icon: ClipboardPlus }}
        className="py-16"
      />
    )
  }
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE))
  const first = page * PAGE_SIZE + 1
  const last = Math.min(total, first + items.length - 1)
  return (
    <Card>
      <CardContent className={cn("space-y-4", query.isPlaceholderData && "opacity-60")}>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Patient code</TableHead>
              <TableHead className="hidden sm:table-cell">Age</TableHead>
              <TableHead className="hidden sm:table-cell">Sex</TableHead>
              <TableHead className="text-right">Assessments</TableHead>
              <TableHead className="hidden md:table-cell">Last assessed</TableHead>
              <TableHead>Latest predicted risk</TableHead>
              <TableHead className="hidden lg:table-cell">Added</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {items.map((p) => (
              <TableRow key={p.id}>
                <TableCell>
                  <Link
                    href={`/patients/${p.id}`}
                    className="font-medium underline-offset-4 hover:underline"
                  >
                    {p.code}
                  </Link>
                </TableCell>
                <TableCell className="hidden tabular-nums sm:table-cell">{p.age ?? "—"}</TableCell>
                <TableCell className="hidden sm:table-cell">{formatSex(p.sex)}</TableCell>
                <TableCell className="text-right tabular-nums">{p.n_assessments}</TableCell>
                <TableCell className="hidden whitespace-nowrap text-muted-foreground md:table-cell">
                  {formatDateTime(p.last_assessment_at)}
                </TableCell>
                <TableCell>
                  {p.last_risk === null ? (
                    <span className="text-sm text-muted-foreground">Not assessed</span>
                  ) : (
                    <RiskBadge risk={p.last_risk} band={p.last_risk_band} />
                  )}
                </TableCell>
                <TableCell className="hidden whitespace-nowrap text-muted-foreground lg:table-cell">
                  {formatDate(p.created_at)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <nav className="flex items-center justify-between gap-2 text-sm" aria-label="Pages">
          <span className="text-muted-foreground">
            {first}–{last} of {total}
          </span>
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              disabled={page === 0}
              onClick={() => setPage((p) => p - 1)}
            >
              <ChevronLeft aria-hidden /> Previous
            </Button>
            <span className="text-muted-foreground tabular-nums">
              Page {page + 1} of {pages}
            </span>
            <Button
              variant="outline"
              size="sm"
              disabled={page + 1 >= pages}
              onClick={() => setPage((p) => p + 1)}
            >
              Next <ChevronRight aria-hidden />
            </Button>
          </div>
        </nav>
      </CardContent>
    </Card>
  )
}
