/**
 * Hospitals the sign-in screens offer, each with its own branding (one login template).
 *
 * These are PLACEHOLDERS. Add a real hospital only with its permission to use its name
 * and logo. Choosing a hospital changes the branding only: the API has no accounts and
 * no per-hospital data separation (that needs backend authorization and tenant-level
 * isolation, which do not exist yet).
 */
export interface Hospital {
  id: string
  name: string
  location: string
  /** Two or three letters shown as the logo until a real logo is supplied. */
  initials: string
  /** Brand colour of the login screen's panel (a dark shade, for white text). */
  accent: string
  placeholder: boolean
}

export const HOSPITALS: readonly Hospital[] = [
  {
    id: "demo-general",
    name: "Demo General Hospital",
    location: "Placeholder city",
    initials: "DG",
    accent: "#102b46",
    placeholder: true,
  },
  {
    id: "demo-cancer-centre",
    name: "Demo Cancer Centre",
    location: "Placeholder city",
    initials: "DC",
    accent: "#0d4f5c",
    placeholder: true,
  },
  {
    id: "demo-chest-institute",
    name: "Demo Chest Institute",
    location: "Placeholder city",
    initials: "DCI",
    accent: "#1b3f6e",
    placeholder: true,
  },
]

export function findHospital(id: string | null | undefined): Hospital | null {
  return HOSPITALS.find((h) => h.id === id) ?? null
}

/** Hospitals whose name or location contains the search text (case ignored). */
export function searchHospitals(text: string, hospitals: readonly Hospital[] = HOSPITALS) {
  const q = text.trim().toLowerCase()
  if (!q) return [...hospitals]
  return hospitals.filter(
    (h) => h.name.toLowerCase().includes(q) || h.location.toLowerCase().includes(q)
  )
}
