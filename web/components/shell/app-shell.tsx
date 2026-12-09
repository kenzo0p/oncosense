"use client"

import { useState, type ReactNode } from "react"

import { SidebarInset, SidebarProvider } from "@/components/ui/sidebar"
import { useMediaQuery } from "@/hooks/use-media-query"

import { AppHeader } from "./app-header"
import { AppSidebar } from "./app-sidebar"
import { Notices } from "./banners"

/**
 * Sidebar, header, notices and the page. A page that renders a `.ct-workspace` turns
 * the whole inset dark and full width (CSS `:has()` in globals.css), so the CT
 * workspace needs no layout of its own and the sidebar never remounts.
 */
export function AppShell({ children }: { children: ReactNode }) {
  // Tablets start with the sidebar collapsed to icons; the user's toggle wins after that.
  const compact = useMediaQuery("(max-width: 1023px)")
  const [choice, setChoice] = useState<boolean | null>(null)
  return (
    <SidebarProvider open={choice ?? !compact} onOpenChange={setChoice}>
      <AppSidebar />
      <SidebarInset className="app-inset min-w-0 bg-background text-foreground">
        <header className="sticky top-0 z-20 bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/80 print:static">
          <AppHeader />
          <Notices />
        </header>
        <div className="app-content mx-auto w-full max-w-7xl flex-1 p-4 md:p-6 print:max-w-none print:px-0">
          {children}
        </div>
      </SidebarInset>
    </SidebarProvider>
  )
}
