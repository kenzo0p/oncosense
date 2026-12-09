"use client"

import { Building2, ChevronRight, LogIn, UserRound } from "lucide-react"
import Link from "next/link"
import { usePathname } from "next/navigation"
import { Suspense } from "react"

import { BrandLockup, HospitalLogo, PRODUCT_NAME } from "@/components/brand"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarRail,
  useSidebar,
} from "@/components/ui/sidebar"
import { useSelectedHospital } from "@/hooks/use-selected-hospital"

import { isActive, NAV_ITEMS } from "./nav-items"

function NavMenu({ pathname }: { pathname: string | null }) {
  const { isMobile, setOpenMobile } = useSidebar()
  return (
    <SidebarMenu className="gap-1">
      {NAV_ITEMS.map((item) => {
        const active = isActive(item.href, pathname)
        return (
          <SidebarMenuItem key={item.href}>
            <SidebarMenuButton
              asChild
              isActive={active}
              size="lg"
              tooltip={{ children: `${item.title}: ${item.description}` }}
              className="text-sidebar-foreground group-data-[collapsible=icon]:p-2! hover:bg-white/8 hover:text-white data-[active=true]:bg-sidebar-accent data-[active=true]:text-white data-[active=true]:shadow-[inset_3px_0_0_var(--sidebar-primary)]"
            >
              <Link
                href={item.href}
                aria-current={active ? "page" : undefined}
                onClick={() => isMobile && setOpenMobile(false)}
              >
                <item.icon className="size-[18px]!" />
                <span className="grid min-w-0 leading-tight">
                  <span className="truncate text-sm font-medium">{item.title}</span>
                  <span className="truncate text-[11px] text-sidebar-muted group-data-[active=true]/menu-button:text-sidebar-foreground">
                    {item.description}
                  </span>
                </span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        )
      })}
    </SidebarMenu>
  )
}

function ActiveNavMenu() {
  return <NavMenu pathname={usePathname()} />
}

function HospitalCard() {
  const [hospital] = useSelectedHospital()
  return (
    <SidebarMenuButton
      asChild
      size="lg"
      tooltip={hospital ? `Hospital: ${hospital.name}` : "Choose a hospital"}
      className="h-auto border border-sidebar-border bg-white/4 py-2 text-sidebar-foreground hover:bg-white/8 hover:text-white"
    >
      <Link href="/login">
        {hospital ? (
          <HospitalLogo
            initials={hospital.initials}
            accent={hospital.accent}
            className="size-8 text-xs ring-1 ring-white/20"
          />
        ) : (
          <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-white/10">
            <Building2 className="size-4" aria-hidden />
          </span>
        )}
        <span className="grid min-w-0 leading-tight">
          <span className="text-[11px] text-sidebar-muted">Hospital</span>
          <span className="truncate text-sm font-medium text-white">
            {hospital?.name ?? "None selected"}
          </span>
          {hospital && (
            <span className="truncate text-[11px] text-sidebar-muted">{hospital.location}</span>
          )}
        </span>
      </Link>
    </SidebarMenuButton>
  )
}

/** No accounts exist yet (the API has no authentication): the profile says so. */
function ProfileRow() {
  return (
    <SidebarMenuButton
      asChild
      size="lg"
      tooltip="Not signed in"
      className="text-sidebar-foreground hover:bg-white/8 hover:text-white"
    >
      <Link href="/login">
        <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-white/10">
          <UserRound className="size-4" aria-hidden />
        </span>
        <span className="grid min-w-0 flex-1 leading-tight">
          <span className="truncate text-sm font-medium text-white">Not signed in</span>
          <span className="truncate text-[11px] text-sidebar-muted">Research prototype</span>
        </span>
        <LogIn className="size-4 text-sidebar-muted" aria-hidden />
      </Link>
    </SidebarMenuButton>
  )
}

export function AppSidebar() {
  return (
    <Sidebar collapsible="icon" className="border-r-0">
      <SidebarHeader className="px-3 pt-4 pb-2">
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton
              size="lg"
              asChild
              tooltip={PRODUCT_NAME}
              className="group-data-[collapsible=icon]:p-0! hover:bg-transparent"
            >
              <Link href="/" aria-label={`${PRODUCT_NAME} dashboard`}>
                <BrandLockup inverted />
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>
      <SidebarContent className="px-1">
        <SidebarGroup>
          <SidebarGroupLabel className="text-sidebar-muted">Workspace</SidebarGroupLabel>
          <SidebarGroupContent>
            {/* usePathname needs a boundary on routes with dynamic params. */}
            <Suspense fallback={<NavMenu pathname={null} />}>
              <ActiveNavMenu />
            </Suspense>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>
      <SidebarFooter className="gap-2 px-3 pb-4">
        <SidebarMenu className="gap-2">
          <SidebarMenuItem>
            <HospitalCard />
          </SidebarMenuItem>
          <SidebarMenuItem>
            <ProfileRow />
          </SidebarMenuItem>
        </SidebarMenu>
        <p className="flex items-center gap-1 px-2 text-[11px] text-sidebar-muted group-data-[collapsible=icon]:hidden">
          <ChevronRight className="size-3" aria-hidden /> Not for clinical use
        </p>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  )
}
