"use client"

import { useState, type ReactNode } from "react"

import { Separator } from "@/components/ui/separator"
import { SidebarInset, SidebarProvider, SidebarTrigger } from "@/components/ui/sidebar"
import { useMediaQuery } from "@/hooks/use-media-query"

import { ApiStatus } from "./api-status"
import { AppSidebar } from "./app-sidebar"
import { DisclaimerBanner, ServingNotice } from "./banners"
import { ThemeToggle } from "./theme-toggle"

export function AppShell({ children }: { children: ReactNode }) {
  // Tablets start with the sidebar collapsed to icons; the user's toggle wins after that.
  const compact = useMediaQuery("(max-width: 1023px)")
  const [choice, setChoice] = useState<boolean | null>(null)
  return (
    <SidebarProvider open={choice ?? !compact} onOpenChange={setChoice}>
      <AppSidebar />
      <SidebarInset className="min-w-0">
        <header className="sticky top-0 z-20 bg-background/90 backdrop-blur supports-[backdrop-filter]:bg-background/75 print:static">
          <div className="flex h-12 items-center gap-2 border-b px-3 md:px-4 print:hidden">
            <SidebarTrigger aria-label="Toggle navigation" />
            <Separator orientation="vertical" className="mr-1 h-4!" />
            <span className="text-sm font-medium">Lung cancer risk</span>
            <div className="ml-auto flex items-center gap-1">
              <ApiStatus />
              <ThemeToggle />
            </div>
          </div>
          <DisclaimerBanner />
        </header>
        <ServingNotice />
        <div className="mx-auto w-full max-w-7xl flex-1 p-4 md:p-6 print:max-w-none print:px-0">
          {children}
        </div>
      </SidebarInset>
    </SidebarProvider>
  )
}
