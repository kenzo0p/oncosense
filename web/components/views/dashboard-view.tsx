"use client"

import { useQuery } from "@tanstack/react-query"
import { Activity, ArrowRight, ClipboardPlus, Eye, ScanLine, TriangleAlert } from "lucide-react"
import Link from "next/link"

import { ChartData, RiskBandDonut, WeeklyChart } from "@/components/charts"
import { StatTile } from "@/components/metric"
import { RiskBadge } from "@/components/risk-badge"
import { CardSkeleton, EmptyState, QueryError, TableSkeleton } from "@/components/states"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import type { Stats } from "@/lib/api/endpoints"
import { assessmentsQuery, statsQuery } from "@/lib/api/queries"
import { formatDateTime, formatPercent } from "@/lib/format"
import { BAND_KEYS, BAND_LABEL, bandDescription } from "@/lib/risk"

const WEEKS = 12

function StatTiles({ stats }: { stats: Stats }) {
  const jobs = stats.ct_jobs
  const cutoffs = stats.risk_band_cutoffs
  const high = stats.risk_band_counts.high
  return (
    <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
      <StatTile
        label="Total assessments"
        value={stats.n_assessments}
        icon={ClipboardPlus}
        tone="teal"
        hint={`${stats.n_patients} patients · ${stats.assessments_per_week.reduce((n, w) => n + w.count, 0)} in the last ${WEEKS} weeks`}
      />
      <StatTile
        label="High-risk assessments"
        // Without cited cut-offs there is no "high" band, so no count is shown.
        value={cutoffs ? high : "—"}
        icon={TriangleAlert}
        tone="rose"
        hint={
          cutoffs
            ? `Predicted risk from ${formatPercent(cutoffs.high_from, 0)} · ${formatPercent(stats.n_assessments ? high / stats.n_assessments : null, 0)} of all`
            : "No risk-band cut-offs are served"
        }
      />
      <StatTile
        label="CT scans analysed"
        value={jobs.done}
        icon={ScanLine}
        tone="blue"
        hint={`${jobs.running} running · ${jobs.queued} queued · ${jobs.failed} failed`}
      />
      <StatTile
        label="Mean predicted risk"
        value={formatPercent(stats.mean_risk)}
        icon={Activity}
        tone="navy"
        hint={`Clinical ${formatPercent(stats.mean_clinical_risk)} · fused ${formatPercent(stats.mean_fused_risk)}`}
      />
    </div>
  )
}

function RiskBandCard({ stats }: { stats: Stats }) {
  const cutoffs = stats.risk_band_cutoffs
  return (
    <Card>
      <CardHeader>
        <CardTitle>Risk bands</CardTitle>
        <CardDescription>All assessments by predicted-risk band</CardDescription>
      </CardHeader>
      <CardContent>
        {cutoffs ? (
          <>
            <RiskBandDonut counts={stats.risk_band_counts} />
            <p className="mt-4 text-xs text-muted-foreground">
              Cut-offs: low below {formatPercent(cutoffs.low_below, 0)}, high from{" "}
              {formatPercent(cutoffs.high_from, 0)}. Source: {cutoffs.source}
            </p>
            <ChartData
              caption="Assessments per risk band"
              columns={["Band", "Assessments", "Meaning"]}
              rows={BAND_KEYS.map((k) => [
                BAND_LABEL[k],
                stats.risk_band_counts[k],
                bandDescription(k, cutoffs),
              ])}
            />
          </>
        ) : (
          <div className="space-y-2 text-sm">
            <p className="text-3xl font-semibold">{stats.risk_band_counts.unbanded}</p>
            <p className="text-muted-foreground">
              assessments without a band.{" "}
              {stats.risk_band_note ??
                "No risk-band cut-offs are served (they need a cited source), so only probabilities are shown."}
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

function RecentAssessments() {
  const query = useQuery(assessmentsQuery({ limit: 8 }))
  if (query.isPending) return <TableSkeleton rows={5} columns={4} />
  if (query.isError)
    return (
      <QueryError
        error={query.error}
        title="Could not load recent assessments"
        onRetry={() => query.refetch()}
      />
    )
  const items = query.data.items
  if (items.length === 0) {
    return (
      <EmptyState
        icon={ClipboardPlus}
        title="No assessments yet"
        description="Assess a patient from their clinical details, optionally with a CT score."
        action={{ label: "New assessment", href: "/assessments/new", icon: ClipboardPlus }}
      />
    )
  }
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>ID</TableHead>
          <TableHead>Patient code</TableHead>
          <TableHead className="hidden sm:table-cell">Date</TableHead>
          <TableHead className="text-right">Predicted risk</TableHead>
          <TableHead className="hidden text-right md:table-cell">Clinical / fused</TableHead>
          <TableHead>Risk band</TableHead>
          <TableHead className="text-right">
            <span className="sr-only">Actions</span>
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {items.map((a) => (
          <TableRow key={a.id}>
            <TableCell className="font-mono text-xs text-muted-foreground">#{a.id}</TableCell>
            <TableCell>
              <Link
                href={`/patients/${a.patient_id}`}
                className="font-medium underline-offset-4 hover:underline"
              >
                {a.patient_code}
              </Link>
            </TableCell>
            <TableCell className="hidden whitespace-nowrap text-muted-foreground sm:table-cell">
              {formatDateTime(a.created_at)}
            </TableCell>
            <TableCell className="text-right font-semibold tabular-nums">
              {formatPercent(a.risk)}
            </TableCell>
            <TableCell className="hidden text-right text-muted-foreground tabular-nums md:table-cell">
              {formatPercent(a.clinical_risk)} /{" "}
              {a.fused_risk !== null ? formatPercent(a.fused_risk) : "—"}
            </TableCell>
            <TableCell>
              <RiskBadge risk={null} band={a.risk_band} size="sm" />
            </TableCell>
            <TableCell className="text-right">
              <Button asChild variant="outline" size="sm">
                <Link href={`/assessments/${a.id}`} aria-label={`View assessment ${a.id}`}>
                  <Eye aria-hidden /> View
                </Link>
              </Button>
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

function DashboardSkeleton() {
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-24 rounded-xl" />
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <CardSkeleton chart />
        <CardSkeleton chart />
      </div>
    </div>
  )
}

export function DashboardView() {
  const stats = useQuery(statsQuery(WEEKS))

  if (stats.isPending) return <DashboardSkeleton />
  if (stats.isError) {
    return (
      <QueryError
        error={stats.error}
        title="Could not load the dashboard"
        onRetry={() => stats.refetch()}
      />
    )
  }
  const data = stats.data
  if (data.n_patients === 0 && data.n_assessments === 0) {
    return (
      <EmptyState
        icon={ClipboardPlus}
        title="Nothing recorded yet"
        description="Start with a clinical risk assessment, or upload a CT scan for nodule analysis. Results will appear here."
        action={{ label: "New assessment", href: "/assessments/new", icon: ClipboardPlus }}
        className="py-16"
      />
    )
  }
  return (
    <div className="space-y-6">
      <StatTiles stats={data} />
      <div className="grid gap-4 lg:grid-cols-2">
        <RiskBandCard stats={data} />
        <Card>
          <CardHeader>
            <CardTitle>Assessments per week</CardTitle>
            <CardDescription>Last {WEEKS} weeks, weeks starting Monday</CardDescription>
          </CardHeader>
          <CardContent>
            <WeeklyChart weeks={data.assessments_per_week} />
          </CardContent>
        </Card>
      </div>
      <Card>
        <CardHeader>
          <CardTitle>Recent assessments</CardTitle>
          <CardDescription>
            The eight most recent, newest first. Risk is the fused risk when a CT score was used,
            else the clinical risk.
          </CardDescription>
          <CardAction>
            <Button asChild variant="ghost" size="sm">
              <Link href="/patients">
                All patients <ArrowRight aria-hidden />
              </Link>
            </Button>
          </CardAction>
        </CardHeader>
        <CardContent>
          <RecentAssessments />
        </CardContent>
      </Card>
    </div>
  )
}
