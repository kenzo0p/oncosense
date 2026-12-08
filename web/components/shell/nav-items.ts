import {
  ChartLine,
  ClipboardPlus,
  Info,
  LayoutDashboard,
  ScanLine,
  Users,
  type LucideIcon,
} from "lucide-react"

export interface NavItem {
  title: string
  href: "/" | "/assessments/new" | "/ct" | "/patients" | "/performance" | "/about"
  icon: LucideIcon
}

export const NAV_ITEMS: readonly NavItem[] = [
  { title: "Dashboard", href: "/", icon: LayoutDashboard },
  { title: "New assessment", href: "/assessments/new", icon: ClipboardPlus },
  { title: "CT analysis", href: "/ct", icon: ScanLine },
  { title: "Patients", href: "/patients", icon: Users },
  { title: "Model performance", href: "/performance", icon: ChartLine },
  { title: "About", href: "/about", icon: Info },
]

/** Whether `href` is the current section (`/patients/3` is in "Patients"). */
export function isActive(href: string, pathname: string | null): boolean {
  if (!pathname) return false
  if (href === "/") return pathname === "/"
  return pathname === href || pathname.startsWith(`${href}/`)
}
