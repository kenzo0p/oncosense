import {
  CircleCheck,
  CircleDashed,
  OctagonAlert,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react"

import type { RiskBand } from "@/lib/api/endpoints"
import { formatPercent } from "@/lib/format"
import { BAND_LABEL, bandKey, type BandKey } from "@/lib/risk"
import { cn } from "@/lib/utils"

/** A different shape per band, so the band reads without colour. */
export const BAND_ICON: Record<BandKey, LucideIcon> = {
  low: CircleCheck,
  intermediate: TriangleAlert,
  high: OctagonAlert,
  unbanded: CircleDashed,
}

// Full class names, so Tailwind sees each one.
const TONE: Record<BandKey, { badge: string; icon: string }> = {
  low: { badge: "border-risk-low/50 bg-risk-low/12", icon: "text-risk-low-ink" },
  intermediate: {
    badge: "border-risk-intermediate/60 bg-risk-intermediate/15",
    icon: "text-risk-intermediate-ink",
  },
  high: { badge: "border-risk-high/50 bg-risk-high/12", icon: "text-risk-high-ink" },
  unbanded: { badge: "border-border bg-muted", icon: "text-risk-none-ink" },
}

const SIZE = {
  sm: "gap-1 px-1.5 py-0.5 text-xs [&_svg]:size-3",
  md: "gap-1.5 px-2 py-0.5 text-xs [&_svg]:size-3.5",
  lg: "gap-2 px-3 py-1.5 text-sm [&_svg]:size-4",
} as const

export interface RiskBadgeProps {
  /** Predicted probability in [0, 1]; `null` hides the number. */
  risk: number | null | undefined
  band: RiskBand | null | undefined
  size?: keyof typeof SIZE
  className?: string
}

/**
 * A risk band with its label, icon and probability: colour is never the only signal.
 * Without a band (no cited cut-offs served) it says "No band".
 */
export function RiskBadge({ risk, band, size = "md", className }: RiskBadgeProps) {
  const key = bandKey(band)
  const Icon = BAND_ICON[key]
  const label = BAND_LABEL[key]
  const percent = risk === null || risk === undefined ? null : formatPercent(risk)
  return (
    <span
      data-band={key}
      className={cn(
        "inline-flex w-fit shrink-0 items-center rounded-full border font-medium whitespace-nowrap text-foreground",
        TONE[key].badge,
        SIZE[size],
        className
      )}
    >
      <Icon className={TONE[key].icon} aria-hidden />
      <span>{label}</span>
      {percent !== null && (
        <span className="font-semibold tabular-nums">
          <span className="sr-only">, predicted risk </span>
          {percent}
        </span>
      )}
    </span>
  )
}
