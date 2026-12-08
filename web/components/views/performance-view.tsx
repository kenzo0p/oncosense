"use client"

import { useQuery } from "@tanstack/react-query"
import { ChartLine, CircleSlash } from "lucide-react"

import { CalibrationChart, RocChart } from "@/components/charts"
import { DataItem } from "@/components/metric"
import { CardSkeleton, EmptyState, QueryError } from "@/components/states"
import { Badge } from "@/components/ui/badge"
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import type { StageMetrics } from "@/lib/api/endpoints"
import { modelMetricsQuery } from "@/lib/api/queries"
import { formatMetric, formatPercent, formatSigned, humanize } from "@/lib/format"

function ciText(
  low: number | null | undefined,
  high: number | null | undefined,
  level: number | null | undefined
) {
  if (low === null || low === undefined || high === null || high === undefined) return null
  return `${Math.round((level ?? 0.95) * 100)}% CI ${formatMetric(low)}–${formatMetric(high)}`
}

interface AucDifference {
  delta?: number
  ci_low?: number
  ci_high?: number
  ci_level?: number
  n?: number
}

function AucDifferences({ diff }: { diff: NonNullable<StageMetrics["auc_difference"]> }) {
  const rows = Object.entries(diff) as [string, AucDifference][]
  if (rows.length === 0) return null
  return (
    <div className="space-y-2">
      <h3 className="text-sm font-medium">AUC difference on the same test patients</h3>
      <ul className="space-y-1 text-sm">
        {rows.map(([name, d]) => (
          <li key={name} className="flex flex-wrap items-baseline gap-x-2">
            <span className="text-muted-foreground">
              {humanize(name.replace("_minus_", " minus ").replace("ctnodule", "nodule model"))}:
            </span>
            <span className="font-semibold tabular-nums">
              {typeof d.delta === "number" ? formatSigned(d.delta, 3) : "—"}
            </span>
            {typeof d.ci_low === "number" && typeof d.ci_high === "number" && (
              <span className="text-xs text-muted-foreground tabular-nums">
                ({Math.round((d.ci_level ?? 0.95) * 100)}% CI {formatSigned(d.ci_low, 3)} to{" "}
                {formatSigned(d.ci_high, 3)})
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}

function StageCard({ stage }: { stage: StageMetrics }) {
  const ci = ciText(stage.auc_ci_low, stage.auc_ci_high, stage.ci_level)
  const prevalence =
    stage.n && stage.n_positive !== null && stage.n_positive !== undefined
      ? stage.n_positive / stage.n
      : null
  return (
    <Card>
      <CardHeader>
        <CardTitle>{stage.label}</CardTitle>
        <CardDescription className="truncate">Run {stage.run}</CardDescription>
        <CardAction>
          <Badge variant="secondary">Stage {stage.stage_number}</Badge>
        </CardAction>
      </CardHeader>
      <CardContent className="space-y-6">
        <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          <DataItem label="AUC">
            <span className="text-2xl font-semibold">{formatMetric(stage.auc)}</span>
            {ci && <span className="block text-xs font-normal text-muted-foreground">{ci}</span>}
          </DataItem>
          <DataItem label="Brier score">
            <span className="text-2xl font-semibold">{formatMetric(stage.brier)}</span>
            <span className="block text-xs font-normal text-muted-foreground">lower is better</span>
          </DataItem>
          <DataItem label={`Test ${stage.unit}s`}>
            <span className="text-2xl font-semibold">{stage.n ?? "—"}</span>
            {prevalence !== null && (
              <span className="block text-xs font-normal text-muted-foreground">
                {stage.n_positive} positive ({formatPercent(prevalence)})
              </span>
            )}
          </DataItem>
          <DataItem label="Bootstrap">
            <span className="text-2xl font-semibold">{stage.n_bootstrap ?? "—"}</span>
            <span className="block text-xs font-normal text-muted-foreground">
              resamples of {stage.unit}s
            </span>
          </DataItem>
        </dl>
        <div className="grid gap-6 md:grid-cols-2">
          <section className="space-y-2">
            <h3 className="text-sm font-medium">ROC curve</h3>
            {stage.roc.length > 0 ? (
              <RocChart stage={stage} />
            ) : (
              <p className="text-sm text-muted-foreground">No ROC points saved.</p>
            )}
          </section>
          <section className="space-y-2">
            <h3 className="text-sm font-medium">
              Calibration{stage.calibration_bins ? ` (${stage.calibration_bins} bins)` : ""}
            </h3>
            {stage.calibration.length > 0 ? (
              <CalibrationChart stage={stage} />
            ) : (
              <p className="text-sm text-muted-foreground">No calibration points saved.</p>
            )}
          </section>
        </div>
        {stage.auc_difference && <AucDifferences diff={stage.auc_difference} />}
      </CardContent>
    </Card>
  )
}

export function PerformanceView() {
  const query = useQuery(modelMetricsQuery())
  if (query.isPending) {
    return (
      <div className="space-y-6">
        <CardSkeleton chart />
        <CardSkeleton chart />
      </div>
    )
  }
  if (query.isError) {
    return (
      <QueryError
        error={query.error}
        title="Could not load model metrics"
        onRetry={() => query.refetch()}
      />
    )
  }
  const available = query.data.stages.filter((s) => s.available)
  const missing = query.data.stages.filter((s) => !s.available)
  return (
    <div className="space-y-6">
      {available.length === 0 ? (
        <EmptyState
          icon={ChartLine}
          title="No served model has test metrics"
          description="Metrics come from each served run's saved test-set evaluation. Train and evaluate a model, then serve its run."
          action={{ label: "See served models", href: "/about" }}
        />
      ) : (
        available.map((stage) => <StageCard key={stage.stage} stage={stage} />)
      )}
      {missing.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Not served</CardTitle>
          </CardHeader>
          <CardContent>
            <ul className="space-y-2 text-sm">
              {missing.map((s) => (
                <li key={s.stage} className="flex items-start gap-2">
                  <CircleSlash
                    className="mt-0.5 size-4 shrink-0 text-muted-foreground"
                    aria-hidden
                  />
                  <span>
                    <span className="font-medium">{s.label}</span>
                    <span className="text-muted-foreground">: {s.reason ?? "not served"}</span>
                  </span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
