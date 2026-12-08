import { RefreshCw, ServerCrash, WifiOff, type LucideIcon } from "lucide-react"
import Link from "next/link"
import type { ReactNode } from "react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { isApiError } from "@/lib/api/client"
import { cn } from "@/lib/utils"

/** A failed request: the API's message, its error code and a retry button. */
export function QueryError({
  error,
  title = "Could not load this data",
  onRetry,
  className,
}: {
  error: unknown
  title?: string
  onRetry?: () => void
  className?: string
}) {
  const api = isApiError(error) ? error : null
  const Icon = api?.isNetworkError ? WifiOff : ServerCrash
  const message = api?.detail ?? (error instanceof Error ? error.message : "Something went wrong.")
  return (
    <Alert variant="destructive" className={cn("items-start", className)}>
      <Icon aria-hidden />
      <AlertTitle>{title}</AlertTitle>
      <AlertDescription>
        <p>{message}</p>
        {api && api.errors.length > 0 && (
          <ul className="mt-1 list-disc pl-4">
            {api.errors.map((e) => (
              <li key={e}>{e}</li>
            ))}
          </ul>
        )}
        <div className="mt-2 flex flex-wrap items-center gap-2">
          {api && (
            <code className="rounded bg-destructive/10 px-1.5 py-0.5 text-xs">
              {api.status ? `HTTP ${api.status} · ` : ""}
              {api.code}
            </code>
          )}
          {onRetry && (
            <Button size="sm" variant="outline" onClick={onRetry}>
              <RefreshCw aria-hidden /> Try again
            </Button>
          )}
        </div>
      </AlertDescription>
    </Alert>
  )
}

/** Nothing to show yet, with what to do about it. */
export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
  className,
}: {
  icon: LucideIcon
  title: string
  description?: ReactNode
  action?: { label: string; href: string; icon?: LucideIcon }
  className?: string
}) {
  const ActionIcon = action?.icon
  return (
    <div
      className={cn(
        "flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed px-6 py-10 text-center",
        className
      )}
    >
      <span className="flex size-10 items-center justify-center rounded-full bg-accent text-accent-foreground">
        <Icon className="size-5" aria-hidden />
      </span>
      <div className="space-y-1">
        <p className="font-medium">{title}</p>
        {description && (
          <p className="mx-auto max-w-md text-sm text-muted-foreground">{description}</p>
        )}
      </div>
      {action && (
        <Button asChild size="sm">
          <Link href={action.href}>
            {ActionIcon && <ActionIcon aria-hidden />}
            {action.label}
          </Link>
        </Button>
      )}
    </div>
  )
}

/** A card-shaped placeholder while data loads. */
export function CardSkeleton({ lines = 3, chart = false }: { lines?: number; chart?: boolean }) {
  return (
    <Card aria-busy="true" aria-label="Loading">
      <CardHeader className="space-y-2">
        <Skeleton className="h-4 w-1/3" />
        <Skeleton className="h-3 w-1/2" />
      </CardHeader>
      <CardContent className="space-y-2">
        {chart ? (
          <Skeleton className="h-56 w-full" />
        ) : (
          Array.from({ length: lines }, (_, i) => (
            <Skeleton key={i} className={cn("h-4", i % 2 ? "w-4/5" : "w-full")} />
          ))
        )}
      </CardContent>
    </Card>
  )
}

/** Rows of a table while it loads. */
export function TableSkeleton({ rows = 5, columns = 5 }: { rows?: number; columns?: number }) {
  return (
    <div className="space-y-2" aria-busy="true" aria-label="Loading">
      <Skeleton className="h-8 w-full" />
      {Array.from({ length: rows }, (_, r) => (
        <div key={r} className="flex gap-3">
          {Array.from({ length: columns }, (_, c) => (
            <Skeleton key={c} className="h-6 flex-1" />
          ))}
        </div>
      ))}
    </div>
  )
}
