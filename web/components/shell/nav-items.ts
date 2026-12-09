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
  description: string
  href: "/" | "/assessments/new" | "/ct" | "/patients" | "/model" | "/about"
  icon: LucideIcon
}

export const NAV_ITEMS: readonly NavItem[] = [
  {
    title: "Dashboard",
    description: "Overview and recent activity",
    href: "/",
    icon: LayoutDashboard,
  },
  {
    title: "New assessment",
    description: "Clinical risk intake",
    href: "/assessments/new",
    icon: ClipboardPlus,
  },
  { title: "CT analysis", description: "Upload and review scans", href: "/ct", icon: ScanLine },
  {
    title: "Patients",
    description: "Records by pseudonymous code",
    href: "/patients",
    icon: Users,
  },
  {
    title: "Model performance",
    description: "Test-set metrics per stage",
    href: "/model",
    icon: ChartLine,
  },
  { title: "About", description: "Project, data and limitations", href: "/about", icon: Info },
]

/** Whether `href` is the current section (`/patients/3` is in "Patients"). */
export function isActive(href: string, pathname: string | null): boolean {
  if (!pathname) return false
  if (href === "/") return pathname === "/"
  return pathname === href || pathname.startsWith(`${href}/`)
}
