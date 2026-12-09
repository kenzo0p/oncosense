"use client"

import { useQuery } from "@tanstack/react-query"
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
  ClipboardPlus,
  Search,
  X,
} from "lucide-react"
import Link from "next/link"
import { useState, type ReactNode } from "react"

import { RiskBadge } from "@/components/risk-badge"
import { EmptyState, QueryError, TableSkeleton } from "@/components/states"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { useDebouncedValue } from "@/hooks/use-debounced-value"
import type { PatientSort } from "@/lib/api/endpoints"
import { patientsQuery } from "@/lib/api/queries"
import { formatDate, formatDateTime, formatSex } from "@/lib/format"
import { ariaSort, DEFAULT_SORT, nextSort, type SortState } from "@/lib/patient-sort"
import { cn } from "@/lib/utils"

const PAGE_SIZE = 20
const SEARCH_DELAY_MS = 300
/** The API's limit on the search text. */
const MAX_SEARCH = 64

function SortableHead({
  column,
  state,
  onSort,
  className,
  children,
}: {
  column: PatientSort
  state: SortState
  onSort: (column: PatientSort) => void
  className?: string
  children: ReactNode
}) {
  const sorted = ariaSort(state, column)
  const Icon = sorted === "ascending" ? ArrowUp : sorted === "descending" ? ArrowDown : ArrowUpDown
  return (
    <TableHead aria-sort={sorted} className={className}>
      <button
        type="button"
        onClick={() => onSort(column)}
        className={cn(
          "-mx-1 inline-flex items-center gap-1 rounded px-1 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
          sorted !== "none" && "text-foreground"
        )}
      >
        {children}
        <Icon className={cn("size-3.5", sorted === "none" && "opacity-40")} aria-hidden />
      </button>
    </TableHead>
  )
}

export function PatientsView() {
  const [search, setSearch] = useState("")
  const [sort, setSort] = useState<SortState>(DEFAULT_SORT)
  const [page, setPage] = useState(0)
  const q = useDebouncedValue(search.trim(), SEARCH_DELAY_MS)
  // Back to the first page when the search or the sort changes.
  const [pageFor, setPageFor] = useState({ q, sort })
  if (pageFor.q !== q || pageFor.sort !== sort) {
    setPageFor({ q, sort })
    setPage(0)
  }

  return (
    <div className="space-y-4">
      <div className="relative max-w-sm">
        <Search
          className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground"
          aria-hidden
        />
        <Input
          type="search"
          value={search}
          maxLength={MAX_SEARCH}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search patient codes"
          aria-label="Search patient codes"
          className="pr-8 pl-8 [&::-webkit-search-cancel-button]:appearance-none"
        />
        {search && (
          <button
            type="button"
            onClick={() => setSearch("")}
            className="absolute top-1/2 right-2 -translate-y-1/2 rounded text-muted-foreground hover:text-foreground"
            aria-label="Clear the search"
          >
            <X className="size-4" aria-hidden />
          </button>
        )}
      </div>
      <PatientsTable
        q={q}
        sort={sort}
        onSort={(column) => setSort((s) => nextSort(s, column))}
        page={page}
        setPage={setPage}
      />
    </div>
  )
}

function PatientsTable({
  q,
  sort,
  onSort,
  page,
  setPage,
}: {
  q: string
  sort: SortState
  onSort: (column: PatientSort) => void
  page: number
  setPage: (update: (page: number) => number) => void
}) {
  const query = useQuery(
    patientsQuery({
      limit: PAGE_SIZE,
      offset: page * PAGE_SIZE,
      ...(q ? { q } : {}),
      ...(sort === DEFAULT_SORT ? {} : sort),
    })
  )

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
  if (total === 0 && q) {
    return (
      <EmptyState
        icon={Search}
        title="No matching patients"
        description={`No patient code contains “${q}”.`}
        className="py-16"
      />
    )
  }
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
              <SortableHead column="code" state={sort} onSort={onSort}>
                Patient code
              </SortableHead>
              <SortableHead
                column="age"
                state={sort}
                onSort={onSort}
                className="hidden sm:table-cell"
              >
                Age
              </SortableHead>
              <SortableHead
                column="sex"
                state={sort}
                onSort={onSort}
                className="hidden sm:table-cell"
              >
                Sex
              </SortableHead>
              <TableHead className="text-right">Assessments</TableHead>
              <SortableHead
                column="last_assessment"
                state={sort}
                onSort={onSort}
                className="hidden md:table-cell"
              >
                Last assessed
              </SortableHead>
              {/* Sorted by risk, which orders the bands too and works without cut-offs. */}
              <SortableHead column="last_risk" state={sort} onSort={onSort}>
                Latest risk (band)
              </SortableHead>
              <SortableHead
                column="added"
                state={sort}
                onSort={onSort}
                className="hidden lg:table-cell"
              >
                Added
              </SortableHead>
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
