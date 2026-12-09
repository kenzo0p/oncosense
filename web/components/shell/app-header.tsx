"use client"

import { Building2, ChevronRight, UserRound } from "lucide-react"
import Link from "next/link"
import { usePathname } from "next/navigation"
import { Fragment, Suspense } from "react"

import { HospitalLogo } from "@/components/brand"
import { Separator } from "@/components/ui/separator"
import { SidebarTrigger } from "@/components/ui/sidebar"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { useSelectedHospital } from "@/hooks/use-selected-hospital"
import { crumbsFor } from "@/lib/breadcrumbs"

import { ApiStatus } from "./api-status"
import { ThemeToggle } from "./theme-toggle"

function Breadcrumbs({ pathname }: { pathname: string | null }) {
  const crumbs = crumbsFor(pathname)
  const title = crumbs.at(-1)!.label
  return (
    <nav aria-label="Breadcrumb" className="min-w-0">
      <ol className="flex min-w-0 items-center gap-1.5 text-sm">
        {crumbs.map((c, i) => (
          <Fragment key={`${c.label}-${i}`}>
            {i > 0 && (
              <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
            )}
            <li className="min-w-0 truncate">
              {c.href ? (
                <Link
                  href={c.href}
                  className="text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"
                >
                  {c.label}
                </Link>
              ) : (
                <span
                  aria-current="page"
                  className={c.label === title ? "font-semibold" : undefined}
                >
                  {c.label}
                </span>
              )}
            </li>
          </Fragment>
        ))}
      </ol>
    </nav>
  )
}

function ActiveBreadcrumbs() {
  return <Breadcrumbs pathname={usePathname()} />
}

function HospitalChip() {
  const [hospital] = useSelectedHospital()
  return (
    <Link
      href="/login"
      className="hidden items-center gap-2 rounded-lg border bg-card px-2 py-1 text-xs hover:bg-muted lg:flex"
    >
      {hospital ? (
        <HospitalLogo
          initials={hospital.initials}
          accent={hospital.accent}
          className="size-6 text-[10px]"
        />
      ) : (
        <Building2 className="size-4 text-muted-foreground" aria-hidden />
      )}
      <span className="max-w-40 truncate">{hospital?.name ?? "Choose a hospital"}</span>
    </Link>
  )
}

export function AppHeader() {
  return (
    <div className="flex h-14 items-center gap-2 border-b bg-card/80 px-3 backdrop-blur md:px-5 print:hidden">
      <SidebarTrigger aria-label="Toggle navigation" />
      <Separator orientation="vertical" className="mr-1 h-5!" />
      {/* usePathname needs a boundary on routes with dynamic params. */}
      <Suspense fallback={<Breadcrumbs pathname={null} />}>
        <ActiveBreadcrumbs />
      </Suspense>
      <div className="ml-auto flex items-center gap-1.5">
        <HospitalChip />
        <ApiStatus />
        <ThemeToggle />
        <Tooltip>
          <TooltipTrigger asChild>
            <Link
              href="/login"
              aria-label="Not signed in: sign in"
              className="flex size-8 items-center justify-center rounded-full bg-secondary text-secondary-foreground hover:bg-muted"
            >
              <UserRound className="size-4" aria-hidden />
            </Link>
          </TooltipTrigger>
          <TooltipContent>Not signed in</TooltipContent>
        </Tooltip>
      </div>
    </div>
  )
}
