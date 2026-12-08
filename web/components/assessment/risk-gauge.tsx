import { BAND_ICON } from "@/components/risk-badge"
import type { RiskBand } from "@/lib/api/endpoints"
import { formatPercent } from "@/lib/format"
import { BAND_COLOR, BAND_LABEL, bandDescription, bandKey, bandOf, type BandKey } from "@/lib/risk"
import { cn } from "@/lib/utils"

// Geometry of the semicircle (SVG user units).
const CX = 120
const CY = 124
const R = 100
const STROKE = 16
const VIEW = "0 0 240 146"

// Full class names, so Tailwind sees each one.
const INK: Record<BandKey, string> = {
  low: "text-risk-low-ink",
  intermediate: "text-risk-intermediate-ink",
  high: "text-risk-high-ink",
  unbanded: "text-risk-none-ink",
}

/** The point at fraction `t` of the arc (0: left end, 1: right end) at `radius`. */
function point(t: number, radius = R): [number, number] {
  const angle = Math.PI * t
  return [CX - radius * Math.cos(angle), CY - radius * Math.sin(angle)]
}

function arc(t0: number, t1: number): string {
  const [x0, y0] = point(t0)
  const [x1, y1] = point(t1)
  return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${R} ${R} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`
}

export interface RiskGaugeProps {
  /** Predicted probability in [0, 1]. */
  risk: number
  /** The API's band cut-offs; the gauge's band and colour follow them. */
  cutoffs?: { low_below: number; high_from: number } | null
  /** The band the API gave, used when the cut-offs are not known. */
  band?: RiskBand | null
  /** What the probability is, e.g. "Clinical model risk". */
  label?: string
  className?: string
}

/**
 * A semicircle gauge of a predicted risk (0 to 100%), coloured by its risk band, with
 * the band's cut-offs marked on the track. The band is also named, with its icon, and
 * the probability is written out: colour is never the only signal. The value arc
 * sweeps in on load unless the user prefers reduced motion.
 */
export function RiskGauge({
  risk,
  cutoffs,
  band,
  label = "Predicted risk",
  className,
}: RiskGaugeProps) {
  const key = cutoffs ? bandOf(risk, cutoffs) : bandKey(band)
  const color = BAND_COLOR[key]
  const t = Math.min(1, Math.max(0, Number.isFinite(risk) ? risk : 0))
  const percent = formatPercent(risk)
  const Icon = BAND_ICON[key]
  const description =
    key !== "unbanded" && !cutoffs
      ? "The band the API gave when this was assessed."
      : bandDescription(key, cutoffs)

  const segments: { key: BandKey; from: number; to: number }[] = cutoffs
    ? [
        { key: "low", from: 0, to: cutoffs.low_below },
        { key: "intermediate", from: cutoffs.low_below, to: cutoffs.high_from },
        { key: "high", from: cutoffs.high_from, to: 1 },
      ].filter((s): s is { key: BandKey; from: number; to: number } => s.to > s.from)
    : []
  const ticks = cutoffs ? [...new Set([cutoffs.low_below, cutoffs.high_from])] : []

  return (
    <div className={cn("flex flex-col items-center gap-3", className)}>
      <div
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(t * 1000) / 10}
        aria-valuetext={`${percent}, ${BAND_LABEL[key]}${key === "unbanded" ? "" : " band"}`}
        data-band={key}
        className="relative w-full max-w-72"
      >
        <svg viewBox={VIEW} className="w-full overflow-visible" aria-hidden>
          {segments.length > 0 ? (
            segments.map((s) => (
              <path
                key={s.key}
                d={arc(s.from, s.to)}
                fill="none"
                stroke={BAND_COLOR[s.key]}
                strokeOpacity={0.22}
                strokeWidth={STROKE}
                data-part="track"
              />
            ))
          ) : (
            <path
              d={arc(0, 1)}
              fill="none"
              stroke="var(--muted)"
              strokeWidth={STROKE}
              data-part="track"
            />
          )}
          <path
            d={arc(0, 1)}
            fill="none"
            stroke={color}
            strokeWidth={STROKE}
            strokeLinecap="round"
            pathLength={100}
            strokeDasharray="100 100"
            style={{ strokeDashoffset: 100 - t * 100 }}
            className="animate-gauge-sweep motion-reduce:animate-none"
            data-part="value"
          />
          <g
            style={{ transform: `rotate(${t * 180}deg)`, transformOrigin: `${CX}px ${CY}px` }}
            className="animate-gauge-turn motion-reduce:animate-none"
          >
            <circle
              cx={CX - R}
              cy={CY}
              r={STROKE / 2 + 2}
              fill="var(--background)"
              stroke={color}
              strokeWidth={4}
            />
          </g>
          {ticks.map((cut) => {
            const [x0, y0] = point(cut, R - STROKE / 2 - 4)
            const [x1, y1] = point(cut, R + STROKE / 2 + 4)
            const [lx, ly] = point(cut, R + STROKE / 2 + 14)
            const anchor = cut < 0.45 ? "end" : cut > 0.55 ? "start" : "middle"
            return (
              <g key={cut} data-part="cutoff">
                <line
                  x1={x0}
                  y1={y0}
                  x2={x1}
                  y2={y1}
                  stroke="var(--foreground)"
                  strokeWidth={1.5}
                />
                <text
                  x={lx}
                  y={ly}
                  textAnchor={anchor}
                  dominantBaseline="middle"
                  className="fill-muted-foreground text-[10px] tabular-nums"
                >
                  {formatPercent(cut, 0)}
                </text>
              </g>
            )
          })}
          <text
            x={CX - R}
            y={CY + 18}
            textAnchor="middle"
            className="fill-muted-foreground text-[10px]"
          >
            0%
          </text>
          <text
            x={CX + R}
            y={CY + 18}
            textAnchor="middle"
            className="fill-muted-foreground text-[10px]"
          >
            100%
          </text>
        </svg>
        <div className="absolute inset-x-0 bottom-3 flex flex-col items-center">
          <span className="text-4xl font-semibold tracking-tight tabular-nums">{percent}</span>
          <span className="text-xs text-muted-foreground">{label}</span>
        </div>
      </div>
      <div className="flex flex-col items-center gap-1 text-center">
        <span className={cn("inline-flex items-center gap-1.5 font-medium", INK[key])}>
          <Icon className="size-4" aria-hidden />
          <span className="text-foreground">
            {BAND_LABEL[key]}
            {key === "unbanded" ? "" : " band"}
          </span>
        </span>
        <span className="max-w-xs text-xs text-muted-foreground">{description}</span>
      </div>
    </div>
  )
}
