"use client"

/**
 * The dashboard's charts (Recharts through shadcn's chart container).
 *
 * Conventions (see the dataviz notes in README): one accent colour for single
 * series; risk-band colours only for risk bands, always with the band named on the
 * axis; hairline horizontal grid; 4px rounded bar ends; every value is also reachable
 * without the tooltip (direct labels or the "Show data" table).
 */
import type { ReactNode } from "react"
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  Scatter,
  ScatterChart,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts"

import { ChartContainer, ChartTooltip, type ChartConfig } from "@/components/ui/chart"
import type { ShapValue, StageMetrics, Stats } from "@/lib/api/endpoints"
import { formatDate, formatMetric, formatPercent, formatSigned, formatWeek } from "@/lib/format"
import { shapLabel } from "@/lib/intake"
import { BAND_COLOR, BAND_KEYS, BAND_LABEL, type BandKey } from "@/lib/risk"
import { cn } from "@/lib/utils"

const GRID = "var(--chart-grid)"
const AXIS = "var(--chart-axis)"
const REFERENCE = "var(--chart-reference)"
const TICK = { fill: "var(--muted-foreground)", fontSize: 12 }

/** The tooltip box: value first and strong, its label after. */
function TooltipBox({
  title,
  rows,
}: {
  title?: ReactNode
  rows: { label: ReactNode; value: ReactNode; color?: string }[]
}) {
  return (
    <div className="grid min-w-36 gap-1 rounded-lg border bg-popover px-2.5 py-1.5 text-xs text-popover-foreground shadow-lg">
      {title && <div className="font-medium">{title}</div>}
      {rows.map((row, i) => (
        <div key={i} className="flex items-center gap-2">
          {row.color && (
            <span
              aria-hidden
              className="h-0.5 w-3 shrink-0 rounded"
              style={{ background: row.color }}
            />
          )}
          <span className="font-semibold tabular-nums">{row.value}</span>
          <span className="text-muted-foreground">{row.label}</span>
        </div>
      ))}
    </div>
  )
}

/** The chart's numbers as a table, folded away under "Show data". */
export function ChartData({
  caption,
  columns,
  rows,
}: {
  caption: string
  columns: string[]
  rows: ReactNode[][]
}) {
  return (
    <details className="group mt-2 text-sm">
      <summary className="cursor-pointer text-xs text-muted-foreground select-none hover:text-foreground">
        Show data
      </summary>
      <div className="mt-2 max-h-64 overflow-auto rounded-md border">
        <table className="w-full text-xs">
          <caption className="sr-only">{caption}</caption>
          <thead className="bg-muted/50 text-left">
            <tr>
              {columns.map((c) => (
                <th key={c} scope="col" className="px-2 py-1.5 font-medium">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr key={r} className="border-t">
                {row.map((cell, c) => (
                  <td key={c} className="px-2 py-1 tabular-nums">
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}

// ---------------------------------------------------------------- risk bands

/**
 * Assessments by risk band as a donut (as the dashboard spec asks), read through its
 * legend: every band is named there with its count and share, so no value is read from
 * an angle alone. A 2px card-coloured gap separates the segments.
 */
export function RiskBandDonut({ counts }: { counts: Stats["risk_band_counts"] }) {
  const total = BAND_KEYS.reduce((n, k) => n + counts[k], 0)
  const data = BAND_KEYS.map((key) => ({ key, label: BAND_LABEL[key], count: counts[key] }))
  const shown = data.filter((d) => d.count > 0)
  const config = Object.fromEntries(
    BAND_KEYS.map((k) => [k, { label: BAND_LABEL[k], color: BAND_COLOR[k] }])
  ) satisfies ChartConfig
  return (
    <div className="flex flex-col items-center gap-4 sm:flex-row lg:flex-col xl:flex-row">
      <div className="relative size-44 shrink-0">
        <ChartContainer config={config} className="aspect-square size-44">
          <PieChart>
            <ChartTooltip
              content={({ active, payload }) => {
                const item = payload?.[0]?.payload as (typeof data)[number] | undefined
                if (!active || !item) return null
                return (
                  <TooltipBox
                    title={item.label}
                    rows={[
                      { label: "assessments", value: item.count, color: BAND_COLOR[item.key] },
                      { label: "of all", value: formatPercent(item.count / total, 0) },
                    ]}
                  />
                )
              }}
            />
            <Pie
              data={shown.length ? shown : [{ key: "unbanded", label: "None", count: 1 }]}
              dataKey="count"
              nameKey="label"
              innerRadius="62%"
              outerRadius="100%"
              startAngle={90}
              endAngle={-270}
              stroke="var(--card)"
              strokeWidth={shown.length > 1 ? 2 : 0}
              isAnimationActive={false}
            >
              {(shown.length ? shown : [{ key: "unbanded" as BandKey }]).map((d) => (
                <Cell
                  key={d.key}
                  fill={shown.length ? BAND_COLOR[d.key as BandKey] : "var(--muted)"}
                />
              ))}
            </Pie>
          </PieChart>
        </ChartContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-2xl font-semibold tabular-nums">{total}</span>
          <span className="text-xs text-muted-foreground">assessments</span>
        </div>
      </div>
      <ul className="w-full min-w-0 space-y-2 text-sm" aria-label="Assessments per risk band">
        {data.map((d) => (
          <li key={d.key} className="flex items-center gap-2">
            <span
              className="size-2.5 shrink-0 rounded-sm"
              style={{ background: BAND_COLOR[d.key as BandKey] }}
              aria-hidden
            />
            <span className="min-w-0 flex-1 truncate">{d.label}</span>
            <span className="font-medium tabular-nums">{d.count}</span>
            <span className="w-10 shrink-0 text-right text-muted-foreground tabular-nums">
              {total ? formatPercent(d.count / total, 0) : "—"}
            </span>
          </li>
        ))}
      </ul>
    </div>
  )
}

// ---------------------------------------------------------------- weekly counts

export function WeeklyChart({ weeks }: { weeks: Stats["assessments_per_week"] }) {
  const data = weeks.map((w) => ({ ...w, label: formatWeek(w.week_start) }))
  const config = { count: { label: "Assessments", color: "var(--chart-1)" } } satisfies ChartConfig
  return (
    <>
      <ChartContainer config={config} className="aspect-auto h-56 w-full">
        <AreaChart data={data} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke={GRID} />
          <XAxis
            dataKey="label"
            tickLine={false}
            axisLine={{ stroke: AXIS }}
            tick={TICK}
            interval="preserveStartEnd"
            minTickGap={16}
          />
          <YAxis allowDecimals={false} tickLine={false} axisLine={false} tick={TICK} width={40} />
          <ChartTooltip
            cursor={{ stroke: AXIS, strokeWidth: 1 }}
            content={({ active, payload }) => {
              const item = payload?.[0]?.payload as (typeof data)[number] | undefined
              if (!active || !item) return null
              return (
                <TooltipBox
                  title={`Week of ${formatDate(item.week_start)}`}
                  rows={[{ label: "assessments", value: item.count, color: "var(--color-count)" }]}
                />
              )
            }}
          />
          <Area
            type="linear"
            dataKey="count"
            stroke="var(--color-count)"
            strokeWidth={2}
            fill="var(--color-count)"
            fillOpacity={0.1}
            dot={false}
            activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }}
            isAnimationActive={false}
          />
        </AreaChart>
      </ChartContainer>
      <ChartData
        caption="Assessments per week"
        columns={["Week starting", "Assessments"]}
        rows={weeks.map((w) => [formatDate(w.week_start), w.count])}
      />
    </>
  )
}

// ---------------------------------------------------------------- SHAP

/**
 * Feature contributions as diverging horizontal bars: orange for contributions
 * associated with a higher predicted risk, blue for a lower one; each bar is labelled
 * with its signed value, so the direction never rests on colour.
 */
/**
 * SHAP values of one patient as horizontal bars, largest |SHAP| first: red bars are
 * associated with higher predicted risk, blue bars with lower. Each label names the
 * input and the patient's value; the signed value sits at the bar's end.
 */
export function ShapChart({ values, unit }: { values: ShapValue[]; unit: string }) {
  const data = [...values]
    .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap))
    .map((v) => ({ ...v, label: shapLabel(v), signed: formatSigned(v.shap) }))
  const max = Math.max(...data.map((d) => Math.abs(d.shap)), 1e-6)
  const config = {
    higher: { label: "Associated with higher predicted risk", color: "var(--shap-higher)" },
    lower: { label: "Associated with lower predicted risk", color: "var(--shap-lower)" },
  } satisfies ChartConfig
  const height = Math.max(160, data.length * 36 + 40)
  return (
    <div>
      <div className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden className="size-2.5 rounded-sm bg-[var(--shap-higher)]" />
          Associated with higher predicted risk (+)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden className="size-2.5 rounded-sm bg-[var(--shap-lower)]" />
          Associated with lower predicted risk (−)
        </span>
      </div>
      <ChartContainer config={config} className="aspect-auto w-full" style={{ height }}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 0, right: 16, left: 8, bottom: 0 }}
          barCategoryGap={4}
          accessibilityLayer
        >
          <CartesianGrid horizontal={false} stroke={GRID} />
          <XAxis
            type="number"
            domain={[-max * 1.35, max * 1.35]}
            tickLine={false}
            axisLine={false}
            tick={TICK}
            tickFormatter={(v: number) => formatSigned(v, 1)}
          />
          <YAxis
            type="category"
            dataKey="label"
            width={200}
            tickLine={false}
            axisLine={false}
            tick={{ ...TICK, fill: "var(--foreground)" }}
          />
          <ReferenceLine x={0} stroke={AXIS} />
          <ChartTooltip
            cursor={{ fill: "var(--muted)" }}
            content={({ active, payload }) => {
              const item = payload?.[0]?.payload as (typeof data)[number] | undefined
              if (!active || !item) return null
              return (
                <div className="max-w-72 rounded-lg border bg-popover px-2.5 py-1.5 text-xs text-popover-foreground shadow-lg">
                  <div className="font-semibold tabular-nums">
                    {item.signed} <span className="font-normal text-muted-foreground">{unit}</span>
                  </div>
                  <div className="mt-0.5 text-muted-foreground">{item.text}</div>
                </div>
              )
            }}
          />
          <Bar dataKey="shap" radius={4} isAnimationActive={false}>
            {data.map((d) => (
              <Cell
                key={d.feature}
                fill={d.shap >= 0 ? "var(--color-higher)" : "var(--color-lower)"}
              />
            ))}
            <LabelList dataKey="signed" content={ShapLabel} />
          </Bar>
        </BarChart>
      </ChartContainer>
      <ChartData
        caption={`SHAP values (${unit})`}
        columns={["Input", "SHAP value", "Meaning"]}
        rows={data.map((d) => [
          d.label,
          d.signed,
          d.direction === "higher"
            ? "Associated with higher predicted risk"
            : d.direction === "lower"
              ? "Associated with lower predicted risk"
              : "No association",
        ])}
      />
    </div>
  )
}

/** A bar's signed value just past its outer end (right of positive bars, left of negative). */
function ShapLabel(props: {
  x?: unknown
  y?: unknown
  width?: unknown
  height?: unknown
  value?: unknown
}) {
  const [x, y, width, height] = [props.x, props.y, props.width, props.height].map(Number)
  if (![x, y, width, height].every(Number.isFinite)) return null
  const text = String(props.value ?? "")
  const negative = text.startsWith("\u2212")
  const left = Math.min(x, x + width)
  const right = Math.max(x, x + width)
  return (
    <text
      x={negative ? left - 4 : right + 4}
      y={y + height / 2}
      dominantBaseline="central"
      textAnchor={negative ? "end" : "start"}
      className="fill-foreground text-xs tabular-nums"
    >
      {text}
    </text>
  )
}

// ---------------------------------------------------------------- ROC and calibration

const UNIT_TICKS = [0, 0.25, 0.5, 0.75, 1]

function DiagonalNote({ children }: { children: ReactNode }) {
  return (
    <p className="mt-1 flex items-center gap-1.5 text-xs text-muted-foreground">
      <svg aria-hidden width="16" height="4" className="shrink-0">
        <line x1="0" y1="2" x2="16" y2="2" stroke={REFERENCE} strokeWidth="1.5" />
      </svg>
      {children}
    </p>
  )
}

export function RocChart({ stage }: { stage: StageMetrics }) {
  const config = { tpr: { label: "ROC curve", color: "var(--chart-1)" } } satisfies ChartConfig
  return (
    <div>
      <ChartContainer config={config} className={cn("aspect-square w-full max-w-80")}>
        <LineChart data={stage.roc} margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis
            type="number"
            dataKey="fpr"
            domain={[0, 1]}
            ticks={UNIT_TICKS}
            tickLine={false}
            axisLine={{ stroke: AXIS }}
            tick={TICK}
            label={{
              value: "False positive rate",
              position: "insideBottom",
              offset: -10,
              fontSize: 12,
              fill: "var(--muted-foreground)",
            }}
          />
          <YAxis
            type="number"
            domain={[0, 1]}
            ticks={UNIT_TICKS}
            tickLine={false}
            axisLine={{ stroke: AXIS }}
            tick={TICK}
            width={58}
            label={{
              value: "True positive rate",
              angle: -90,
              position: "insideLeft",
              offset: 6,
              fontSize: 12,
              fill: "var(--muted-foreground)",
            }}
          />
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke={REFERENCE}
            strokeWidth={1.5}
            ifOverflow="hidden"
          />
          <ChartTooltip
            cursor={{ stroke: AXIS }}
            content={({ active, payload }) => {
              const p = payload?.[0]?.payload as { fpr: number; tpr: number } | undefined
              if (!active || !p) return null
              return (
                <TooltipBox
                  rows={[
                    {
                      label: "true positive rate",
                      value: formatMetric(p.tpr, 2),
                      color: "var(--color-tpr)",
                    },
                    { label: "false positive rate", value: formatMetric(p.fpr, 2) },
                  ]}
                />
              )
            }}
          />
          <Line
            type="linear"
            dataKey="tpr"
            stroke="var(--color-tpr)"
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ChartContainer>
      <DiagonalNote>Chance (AUC 0.5)</DiagonalNote>
    </div>
  )
}

export function CalibrationChart({ stage }: { stage: StageMetrics }) {
  const config = { observed: { label: "Observed", color: "var(--chart-1)" } } satisfies ChartConfig
  const data = stage.calibration
  return (
    <div>
      <ChartContainer config={config} className="aspect-square w-full max-w-80">
        <ScatterChart margin={{ top: 8, right: 12, left: 0, bottom: 16 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis
            type="number"
            dataKey="mean_predicted"
            domain={[0, 1]}
            ticks={UNIT_TICKS}
            tickLine={false}
            axisLine={{ stroke: AXIS }}
            tick={TICK}
            label={{
              value: "Mean predicted risk",
              position: "insideBottom",
              offset: -10,
              fontSize: 12,
              fill: "var(--muted-foreground)",
            }}
          />
          <YAxis
            type="number"
            dataKey="observed"
            domain={[0, 1]}
            ticks={UNIT_TICKS}
            tickLine={false}
            axisLine={{ stroke: AXIS }}
            tick={TICK}
            width={58}
            label={{
              value: "Observed fraction",
              angle: -90,
              position: "insideLeft",
              offset: 6,
              fontSize: 12,
              fill: "var(--muted-foreground)",
            }}
          />
          <ZAxis type="number" dataKey="count" range={[48, 48]} />
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke={REFERENCE}
            strokeWidth={1.5}
            ifOverflow="hidden"
          />
          <ChartTooltip
            cursor={false}
            content={({ active, payload }) => {
              const p = payload?.[0]?.payload as (typeof data)[number] | undefined
              if (!active || !p) return null
              return (
                <TooltipBox
                  title={`${p.count} patients`}
                  rows={[
                    {
                      label: "observed",
                      value: formatPercent(p.observed),
                      color: "var(--color-observed)",
                    },
                    { label: "mean predicted", value: formatPercent(p.mean_predicted) },
                  ]}
                />
              )
            }}
          />
          <Scatter
            data={data}
            fill="var(--color-observed)"
            line={{ stroke: "var(--color-observed)", strokeWidth: 2 }}
            stroke="var(--card)"
            strokeWidth={2}
            isAnimationActive={false}
          />
        </ScatterChart>
      </ChartContainer>
      <DiagonalNote>Perfect calibration</DiagonalNote>
      <ChartData
        caption={`Calibration of ${stage.label}`}
        columns={["Mean predicted", "Observed", "Patients"]}
        rows={data.map((p) => [
          formatPercent(p.mean_predicted),
          formatPercent(p.observed),
          p.count,
        ])}
      />
    </div>
  )
}

// ---------------------------------------------------------------- risk history

export function RiskHistoryChart({
  points,
  cutoffs,
}: {
  points: { created_at: string; risk: number; label: string }[]
  cutoffs: { low_below: number; high_from: number } | null
}) {
  const data = points.map((p, i) => ({ ...p, index: i + 1, pct: p.risk }))
  const config = { pct: { label: "Predicted risk", color: "var(--chart-1)" } } satisfies ChartConfig
  return (
    <ChartContainer config={config} className="aspect-auto h-56 w-full">
      <LineChart data={data} margin={{ top: 8, right: 16, left: -8, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke={GRID} />
        <XAxis
          dataKey="label"
          tickLine={false}
          axisLine={{ stroke: AXIS }}
          tick={TICK}
          minTickGap={16}
        />
        <YAxis
          domain={[0, 1]}
          ticks={UNIT_TICKS}
          tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
          tickLine={false}
          axisLine={false}
          tick={TICK}
          width={44}
        />
        {cutoffs && (
          <>
            <ReferenceLine
              y={cutoffs.low_below}
              stroke={REFERENCE}
              label={{
                value: "Low below",
                position: "insideBottomRight",
                fontSize: 11,
                fill: "var(--muted-foreground)",
              }}
            />
            <ReferenceLine
              y={cutoffs.high_from}
              stroke={REFERENCE}
              label={{
                value: "High from",
                position: "insideTopRight",
                fontSize: 11,
                fill: "var(--muted-foreground)",
              }}
            />
          </>
        )}
        <ChartTooltip
          cursor={{ stroke: AXIS }}
          content={({ active, payload }) => {
            const p = payload?.[0]?.payload as (typeof data)[number] | undefined
            if (!active || !p) return null
            return (
              <TooltipBox
                title={formatDate(p.created_at)}
                rows={[
                  {
                    label: "predicted risk",
                    value: formatPercent(p.risk),
                    color: "var(--color-pct)",
                  },
                ]}
              />
            )
          }}
        />
        <Line
          type="linear"
          dataKey="pct"
          stroke="var(--color-pct)"
          strokeWidth={2}
          dot={{ r: 4, strokeWidth: 2, stroke: "var(--card)", fill: "var(--color-pct)" }}
          activeDot={{ r: 5 }}
          isAnimationActive={false}
        />
      </LineChart>
    </ChartContainer>
  )
}
