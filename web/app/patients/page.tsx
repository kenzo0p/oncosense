import type { Metadata } from "next"

import { PageHeader } from "@/components/page-header"
import { PatientsView } from "@/components/views/patients-view"

export const metadata: Metadata = { title: "Patients" }

export default function PatientsPage() {
  return (
    <>
      <PageHeader
        title="Patients"
        description="Patients under pseudonymous codes with their latest predicted risk: search by code, sort by any column. No names or identifiers are stored."
      />
      <PatientsView />
    </>
  )
}
