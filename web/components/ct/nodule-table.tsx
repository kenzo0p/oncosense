"use client"

import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import type { CTJob } from "@/lib/api/endpoints"
import { probabilityColor } from "@/lib/ct-job"
import { formatPercent } from "@/lib/format"
import { cn } from "@/lib/utils"

type Nodule = NonNullable<CTJob["nodules"]>[number]

/** A malignancy probability: its percentage beside a swatch shaded by it (no bands). */
export function ProbabilityBadge({ p }: { p: number }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-sm font-semibold tabular-nums">
      <span
        aria-hidden
        className="size-2.5 rounded-full"
        style={{ backgroundColor: probabilityColor(p) }}
      />
      {formatPercent(p)}
    </span>
  )
}

function mm(v: number): string {
  return Number.isInteger(v) ? String(v) : v.toFixed(1)
}

/**
 * The scored nodules. A row (or Enter / Space on it) selects that nodule for the slice
 * viewer when the job has slices.
 */
export function NoduleTable({
  nodules,
  selectable,
  selected,
  onSelect,
  compact = false,
}: {
  nodules: readonly Nodule[]
  selectable: boolean
  selected: number | null
  onSelect: (id: number) => void
  /** For a narrow panel: the location goes under the size. */
  compact?: boolean
}) {
  return (
    <Table aria-label="Nodules">
      <TableHeader>
        <TableRow>
          <TableHead className="w-10">#</TableHead>
          {!compact && <TableHead>Location x, y, z (mm)</TableHead>}
          <TableHead>{compact ? "Size, location" : "Diameter"}</TableHead>
          <TableHead className="text-right">
            {compact ? "Score" : "Malignancy probability"}
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {nodules.map((n) => {
          const isSelected = selectable && selected === n.id
          return (
            <TableRow
              key={n.id}
              data-state={isSelected ? "selected" : undefined}
              aria-selected={selectable ? isSelected : undefined}
              tabIndex={selectable ? 0 : undefined}
              className={cn(
                isSelected && "bg-primary/15! shadow-[inset_3px_0_0_var(--primary)]",
                selectable &&
                  "cursor-pointer focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring"
              )}
              onClick={selectable ? () => onSelect(n.id) : undefined}
              onKeyDown={
                selectable
                  ? (e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault()
                        onSelect(n.id)
                      }
                    }
                  : undefined
              }
            >
              <TableCell className="font-medium">{n.id}</TableCell>
              {!compact && (
                <TableCell className="tabular-nums">
                  {mm(n.x)}, {mm(n.y)}, {mm(n.z)}
                </TableCell>
              )}
              <TableCell className="tabular-nums">
                <span>{n.diameter_mm === null ? "—" : `${mm(n.diameter_mm)} mm`}</span>
                {compact && (
                  <span className="block text-[11px] text-muted-foreground">
                    <span className="sr-only">at x, y, z (mm) </span>
                    {mm(n.x)}, {mm(n.y)}, {mm(n.z)}
                  </span>
                )}
              </TableCell>
              <TableCell className="text-right">
                <ProbabilityBadge p={n.malignancy_prob} />
              </TableCell>
            </TableRow>
          )
        })}
      </TableBody>
    </Table>
  )
}
