import type { LucideIcon } from "lucide-react"
import type { ReactNode } from "react"

import { Card, CardContent } from "@/components/ui/card"
import { cn } from "@/lib/utils"

const TILE_TONE = {
  teal: "bg-teal/12 text-teal-ink",
  blue: "bg-blue/12 text-blue",
  rose: "bg-risk-high/10 text-risk-high-ink",
  navy: "bg-navy/8 text-navy dark:bg-white/10 dark:text-foreground",
} as const

/** A headline number with its label and an icon on a tinted tile (a KPI card). */
export function StatTile({
  label,
  value,
  hint,
  icon: Icon,
  tone = "teal",
}: {
  label: string
  value: ReactNode
  hint?: ReactNode
  icon?: LucideIcon
  tone?: keyof typeof TILE_TONE
}) {
  return (
    <Card className="gap-0 py-4">
      <CardContent className="flex items-start gap-3 px-4">
        {Icon && (
          <span
            className={cn(
              "flex size-10 shrink-0 items-center justify-center rounded-xl",
              TILE_TONE[tone]
            )}
            aria-hidden
          >
            <Icon className="size-5" />
          </span>
        )}
        <div className="min-w-0 space-y-0.5">
          <div className="text-sm font-medium text-muted-foreground">{label}</div>
          <div className="text-2xl font-semibold tracking-tight tabular-nums">{value}</div>
          {hint && <div className="text-xs text-muted-foreground">{hint}</div>}
        </div>
      </CardContent>
    </Card>
  )
}

/** A label and value pair in a definition list. */
export function DataItem({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="space-y-0.5">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="text-sm font-medium">{children}</dd>
    </div>
  )
}
