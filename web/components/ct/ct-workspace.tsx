import type { ReactNode } from "react"

/**
 * The CT radiology workspace: always dark, edge to edge. The class also darkens the
 * shell around it (globals.css), so the header and notices match.
 */
export function CtWorkspace({
  title,
  description,
  children,
}: {
  title: string
  description: ReactNode
  children: ReactNode
}) {
  return (
    <div className="ct-workspace dark min-h-[calc(100svh-7.5rem)] bg-background p-4 text-foreground md:p-6">
      <div className="mb-5 space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        <p className="max-w-3xl text-sm text-muted-foreground">{description}</p>
      </div>
      {children}
    </div>
  )
}
