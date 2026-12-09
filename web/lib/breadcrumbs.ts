/** The header's breadcrumbs for a path; the last one is the page title. */
export interface Crumb {
  label: string
  href?: string
}

const SECTIONS: Record<string, string> = {
  "": "Dashboard",
  assessments: "Assessments",
  ct: "CT analysis",
  patients: "Patients",
  model: "Model performance",
  about: "About",
  login: "Sign in",
}

export function crumbsFor(pathname: string | null): Crumb[] {
  const parts = (pathname ?? "/").split("/").filter(Boolean)
  const [section = "", id] = parts
  if (section === "" || parts.length === 0) return [{ label: "Dashboard" }]
  if (section === "assessments") {
    if (id === "new") return [{ label: "New assessment" }]
    if (id) return [{ label: "Dashboard", href: "/" }, { label: `Assessment #${id}` }]
  }
  if (section === "ct" && id) {
    return [{ label: "CT analysis", href: "/ct" }, { label: `Job ${id.slice(0, 8)}` }]
  }
  if (section === "patients" && id) {
    return [{ label: "Patients", href: "/patients" }, { label: `Patient #${id}` }]
  }
  const label = SECTIONS[section]
  if (label) return [{ label }]
  return [{ label: decodeURIComponent(section) }]
}
