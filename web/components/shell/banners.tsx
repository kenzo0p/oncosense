"use client"

import { useQuery } from "@tanstack/react-query"
import { FlaskConical, ShieldAlert } from "lucide-react"

import { healthQuery } from "@/lib/api/queries"

export const PROTOTYPE_NOTICE = "Research decision-support prototype, not for clinical use"

/** Shown on every page: the dashboard is not a medical device. */
export function DisclaimerBanner() {
  return (
    <div
      role="note"
      aria-label="Disclaimer"
      className="flex items-center gap-2 border-b border-notice-border bg-notice px-4 py-1.5 text-xs font-medium text-notice-foreground md:px-6"
    >
      <ShieldAlert className="size-3.5 shrink-0" aria-hidden />
      <span>{PROTOTYPE_NOTICE}.</span>
    </div>
  )
}

/** The API's serving notice (e.g. the synthetic demo), when it sends one. */
export function ServingNotice() {
  const { data } = useQuery(healthQuery())
  if (!data?.notice) return null
  return (
    <div
      role="note"
      aria-label="Serving notice"
      className="flex items-start gap-2 border-b bg-muted px-4 py-1.5 text-xs text-muted-foreground md:px-6"
    >
      <FlaskConical className="mt-0.5 size-3.5 shrink-0" aria-hidden />
      <span>{data.notice}</span>
    </div>
  )
}
