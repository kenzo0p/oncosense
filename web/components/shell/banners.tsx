"use client"

import { useQuery } from "@tanstack/react-query"
import { FlaskConical, ShieldAlert } from "lucide-react"

import { healthQuery } from "@/lib/api/queries"

export const PROTOTYPE_NOTICE = "Research prototype, not for clinical use"
export const DEMO_NOTICE = "Synthetic demo data is being served"

/** Shown on every page: the dashboard is not a medical device. */
export function DisclaimerBanner() {
  return (
    <div
      role="note"
      aria-label="Disclaimer"
      className="flex min-w-0 items-center gap-2 rounded-lg border border-notice-border bg-notice px-3 py-1.5 text-xs font-medium text-notice-foreground"
    >
      <ShieldAlert className="size-4 shrink-0" aria-hidden />
      <span>{PROTOTYPE_NOTICE}.</span>
    </div>
  )
}

/** The API's serving notice (the synthetic demo), when it sends one. */
export function ServingNotice() {
  const { data } = useQuery(healthQuery())
  if (!data?.notice) return null
  return (
    <div
      role="note"
      aria-label="Serving notice"
      className="flex min-w-0 items-start gap-2 rounded-lg border border-info-border bg-info px-3 py-1.5 text-xs text-info-foreground"
    >
      <FlaskConical className="mt-px size-4 shrink-0" aria-hidden />
      <span>
        <span className="font-medium">{DEMO_NOTICE}.</span>{" "}
        <span className="opacity-90">{data.notice}</span>
      </span>
    </div>
  )
}

/** Both notices, side by side where there is room. */
export function Notices() {
  return (
    <div className="grid gap-2 px-4 pt-3 md:px-6 lg:grid-cols-[auto_minmax(0,1fr)] print:px-0">
      <DisclaimerBanner />
      <ServingNotice />
    </div>
  )
}
