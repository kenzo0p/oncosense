"use client"

import { ArrowRight, Check, Search } from "lucide-react"
import Link from "next/link"
import { useRouter } from "next/navigation"
import { useState } from "react"

import { HospitalLogo } from "@/components/brand"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { useSelectedHospital } from "@/hooks/use-selected-hospital"
import { HOSPITALS, searchHospitals } from "@/lib/hospitals"
import { cn } from "@/lib/utils"

/** Screen 1: search the hospitals, pick one, continue to its login. */
export function HospitalSelect() {
  const router = useRouter()
  const [current, select] = useSelectedHospital()
  const [query, setQuery] = useState("")
  const [picked, setPicked] = useState<string | null>(null)
  const chosen = picked ?? current?.id ?? null
  const shown = searchHospitals(query, HOSPITALS)

  return (
    <div className="space-y-6">
      <div className="relative">
        <Search
          className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
          aria-hidden
        />
        <Input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search hospitals by name or city"
          aria-label="Search hospitals"
          className="h-11 pl-9 [&::-webkit-search-cancel-button]:appearance-none"
        />
      </div>

      {shown.length === 0 ? (
        <p className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
          No hospital matches “{query.trim()}”.
        </p>
      ) : (
        <div role="radiogroup" aria-label="Hospital" className="grid gap-3 sm:grid-cols-2">
          {shown.map((h) => {
            const active = chosen === h.id
            return (
              <button
                key={h.id}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => setPicked(h.id)}
                onDoubleClick={() => {
                  select(h.id)
                  router.push(`/login/${h.id}`)
                }}
                className={cn(
                  "relative flex items-center gap-3 rounded-xl border bg-card p-4 text-left shadow-card transition-colors outline-none hover:border-teal/60 focus-visible:ring-3 focus-visible:ring-ring/50",
                  active && "border-teal ring-1 ring-teal"
                )}
              >
                <HospitalLogo initials={h.initials} accent={h.accent} className="size-11" />
                <span className="min-w-0">
                  <span className="block truncate font-medium">{h.name}</span>
                  <span className="block text-xs text-muted-foreground">{h.location}</span>
                  {h.placeholder && (
                    <span className="mt-1 inline-block rounded bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground uppercase">
                      Example entry
                    </span>
                  )}
                </span>
                {active && (
                  <Check className="absolute top-3 right-3 size-4 text-teal-ink" aria-hidden />
                )}
              </button>
            )
          })}
        </div>
      )}

      <div className="flex flex-col-reverse gap-3 sm:flex-row sm:items-center sm:justify-between">
        <Link href="/" className="text-sm text-muted-foreground underline-offset-4 hover:underline">
          Continue to the dashboard without signing in
        </Link>
        <Button
          size="lg"
          disabled={!chosen}
          onClick={() => {
            if (!chosen) return
            select(chosen)
            router.push(`/login/${chosen}`)
          }}
        >
          Continue <ArrowRight aria-hidden />
        </Button>
      </div>
    </div>
  )
}
