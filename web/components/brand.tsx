import { cn } from "@/lib/utils"

export const PRODUCT_NAME = "OncoSense"
export const PRODUCT_TAGLINE = "Lung cancer risk research"

/** The OncoSense mark: a pair of lungs on a teal tile. */
export function BrandMark({ className }: { className?: string }) {
  return (
    <span
      className={cn(
        "flex aspect-square size-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-teal to-blue text-white shadow-sm",
        className
      )}
      aria-hidden
    >
      <svg
        viewBox="0 0 24 24"
        className="size-5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
      >
        <path d="M12 3v7m0 0-2.5 2.5M12 10l2.5 2.5" strokeLinecap="round" strokeLinejoin="round" />
        <path
          d="M9.5 7.5C7 7.5 4 11 4 16c0 2.2 1 3.5 2.6 3.5 2 0 3.4-1.4 3.4-4V9.4c0-1-.2-1.9-.5-1.9Z"
          strokeLinejoin="round"
        />
        <path
          d="M14.5 7.5C17 7.5 20 11 20 16c0 2.2-1 3.5-2.6 3.5-2 0-3.4-1.4-3.4-4V9.4c0-1 .2-1.9.5-1.9Z"
          strokeLinejoin="round"
        />
      </svg>
    </span>
  )
}

/** The mark with the product name and tagline. */
export function BrandLockup({ inverted = false }: { inverted?: boolean }) {
  return (
    <span className="flex min-w-0 items-center gap-2.5">
      <BrandMark />
      <span className="grid min-w-0 leading-tight">
        <span
          className={cn(
            "truncate text-base font-semibold tracking-tight",
            inverted && "text-white"
          )}
        >
          {PRODUCT_NAME}
        </span>
        <span
          className={cn(
            "truncate text-xs",
            inverted ? "text-sidebar-muted" : "text-muted-foreground"
          )}
        >
          {PRODUCT_TAGLINE}
        </span>
      </span>
    </span>
  )
}

/** A hospital's logo until a real one is supplied: its initials on its brand colour. */
export function HospitalLogo({
  initials,
  accent,
  className,
}: {
  initials: string
  accent: string
  className?: string
}) {
  return (
    <span
      className={cn(
        "flex size-10 shrink-0 items-center justify-center rounded-lg text-sm font-semibold text-white",
        className
      )}
      style={{ background: accent }}
      aria-hidden
    >
      {initials}
    </span>
  )
}
