import { Scale } from "lucide-react"

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { formatPercent } from "@/lib/format"
import { DISAGREEMENT_RATIO, riskRatio } from "@/lib/risk"

function ratioText(ratio: number): string {
  return Number.isFinite(ratio) ? `${ratio.toFixed(1)}×` : "many times"
}

function Row({
  label,
  detail,
  value,
  scale,
  color,
}: {
  label: string
  detail: string
  value: number | null
  scale: number
  color: string
}) {
  const width = value === null ? 0 : Math.max(1, (value / scale) * 100)
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-3">
        <div>
          <p className="text-sm font-medium">{label}</p>
          <p className="text-xs text-muted-foreground">{detail}</p>
        </div>
        {value === null ? (
          <p className="text-sm font-medium whitespace-nowrap text-muted-foreground">
            Not available
          </p>
        ) : (
          <p className="text-xl font-semibold tabular-nums">{formatPercent(value)}</p>
        )}
      </div>
      <div className="h-2.5 rounded-full bg-muted" aria-hidden>
        {value !== null && (
          <div className="h-full rounded-full" style={{ width: `${width}%`, background: color }} />
        )}
      </div>
    </div>
  )
}

/**
 * The clinical model's risk next to PLCOm2012's, on one scale, with a note when they
 * differ by more than `DISAGREEMENT_RATIO` times (or why PLCOm2012 has no value).
 */
export function RiskComparison({
  clinical,
  plco,
  plcoNote,
  horizonYears,
  fused,
}: {
  clinical: number
  plco: number | null
  plcoNote: string | null
  horizonYears: number
  /** Whether the banded risk is the fused one (so the gauge is not this card's number). */
  fused: boolean
}) {
  const ratio = riskRatio(clinical, plco)
  const disagree = ratio !== null && ratio > DISAGREEMENT_RATIO
  const scale = Math.max(clinical, plco ?? 0, 1e-6) * 1.1
  const higher = plco !== null && plco > clinical ? "PLCOm2012" : "The clinical model"
  return (
    <Card>
      <CardHeader>
        <CardTitle>Clinical model vs PLCOm2012</CardTitle>
        <CardDescription>
          The served model&apos;s risk next to the published PLCOm2012 model&apos;s, from the same
          inputs.
          {fused && " The gauge shows the fused risk; this compares the clinical model alone."}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        <Row
          label="Clinical model"
          detail="This system's Stage 1 model"
          value={clinical}
          scale={scale}
          color="var(--chart-1)"
        />
        <Row
          label="PLCOm2012"
          detail={`Lung cancer within ${horizonYears} years (Tammemägi et al., 2013)`}
          value={plco}
          scale={scale}
          color="var(--chart-reference)"
        />
        {plco === null ? (
          <p className="text-sm text-muted-foreground" data-testid="plco-note">
            {plcoNote ?? "PLCOm2012 gave no value for these inputs."}
          </p>
        ) : ratio !== null && !disagree ? (
          <p className="text-sm text-muted-foreground">
            The two estimates are within {DISAGREEMENT_RATIO}× of each other ({ratioText(ratio)}).
          </p>
        ) : null}
        {disagree && ratio !== null && (
          <div
            role="note"
            className="flex gap-2.5 rounded-lg border border-caution-border bg-caution p-3 text-sm text-caution-foreground"
          >
            <Scale className="mt-0.5 size-4 shrink-0" aria-hidden />
            <p>
              <span className="font-medium">
                {higher}&apos;s estimate is {ratioText(ratio)} the other&apos;s.
              </span>{" "}
              The two models use different inputs, training data and outcome definitions, so a gap
              of more than {DISAGREEMENT_RATIO}× is worth checking against the inputs. It does not
              say which estimate is right.
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
