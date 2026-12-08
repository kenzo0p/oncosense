"use client"

import { useQuery } from "@tanstack/react-query"
import Link from "next/link"

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { healthQuery } from "@/lib/api/queries"
import { cn } from "@/lib/utils"

/** A small "API connected / unreachable" indicator for the top bar. */
export function ApiStatus() {
  const { data, error, isPending } = useQuery(healthQuery())
  const served = data ? Object.values(data.models).filter((m) => m.available).length : 0
  const state = isPending ? "checking" : error ? "down" : "up"
  const label = { checking: "Checking API…", down: "API unreachable", up: "API connected" }[state]
  const detail =
    state === "up" && data
      ? `Version ${data.version}; ${served} of ${Object.keys(data.models).length} models served.`
      : state === "down"
        ? (error?.message ?? "The API did not answer.")
        : "Contacting the API."
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Link
          href="/about"
          className="inline-flex items-center gap-2 rounded-md px-2 py-1 text-xs text-muted-foreground hover:bg-muted"
        >
          <span
            aria-hidden
            className={cn(
              "size-2 rounded-full",
              state === "up" && "bg-risk-low",
              state === "down" && "bg-risk-high",
              state === "checking" && "animate-pulse bg-risk-none"
            )}
          />
          <span className="hidden sm:inline">{label}</span>
          <span className="sr-only sm:hidden">{label}</span>
        </Link>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">{detail}</TooltipContent>
    </Tooltip>
  )
}
