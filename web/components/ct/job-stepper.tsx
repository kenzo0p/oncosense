import { Check, CircleDashed, LoaderCircle, Minus, X } from "lucide-react"

import type { JobStep, StepState } from "@/lib/ct-job"
import { cn } from "@/lib/utils"

const ICON: Record<StepState, typeof Check> = {
  complete: Check,
  current: LoaderCircle,
  pending: CircleDashed,
  skipped: Minus,
  failed: X,
}

const STATE_TEXT: Record<StepState, string> = {
  complete: "done",
  current: "in progress",
  pending: "not started",
  skipped: "not used",
  failed: "failed",
}

/** The job's steps in order; each is marked by an icon and its state in words. */
export function JobStepper({ steps }: { steps: readonly JobStep[] }) {
  return (
    <ol className="grid gap-3 sm:grid-cols-5 sm:gap-2" aria-label="Analysis steps">
      {steps.map((step, i) => {
        const Icon = ICON[step.state]
        return (
          <li
            key={step.key}
            data-state={step.state}
            aria-current={step.state === "current" ? "step" : undefined}
            className="group flex items-start gap-3 sm:flex-col sm:items-center sm:gap-2 sm:text-center"
          >
            <div className="flex items-center sm:w-full">
              <span
                aria-hidden
                className={cn(
                  "hidden h-px flex-1 sm:block",
                  i === 0 ? "invisible" : "bg-border group-data-[state=complete]:bg-primary"
                )}
              />
              <span
                className={cn(
                  "flex size-8 shrink-0 items-center justify-center rounded-full border-2",
                  "group-data-[state=complete]:border-primary group-data-[state=complete]:bg-primary group-data-[state=complete]:text-primary-foreground",
                  "group-data-[state=current]:border-primary group-data-[state=current]:text-primary",
                  "group-data-[state=pending]:border-border group-data-[state=pending]:text-muted-foreground",
                  "group-data-[state=skipped]:border-dashed group-data-[state=skipped]:text-muted-foreground",
                  "group-data-[state=failed]:border-destructive group-data-[state=failed]:bg-destructive group-data-[state=failed]:text-white"
                )}
              >
                <Icon
                  className={cn("size-4", step.state === "current" && "animate-spin")}
                  aria-hidden
                />
              </span>
              <span
                aria-hidden
                className={cn(
                  "hidden h-px flex-1 sm:block",
                  i === steps.length - 1 ? "invisible" : "bg-border"
                )}
              />
            </div>
            <div className="min-w-0 space-y-0.5">
              <p
                className={cn(
                  "text-sm font-medium",
                  (step.state === "pending" || step.state === "skipped") && "text-muted-foreground"
                )}
              >
                {step.label}
                <span className="sr-only">: {STATE_TEXT[step.state]}</span>
              </p>
              {step.state === "skipped" && (
                <p className="text-xs text-muted-foreground" aria-hidden>
                  Not used
                </p>
              )}
            </div>
          </li>
        )
      })}
    </ol>
  )
}
