import type { Metadata } from "next"

import { PageHeader } from "@/components/page-header"
import { PatientsView } from "@/components/views/patients-view"

export const metadata: Metadata = { title: "Patients" }

export default function PatientsPage() {
  return (
    <>
      <PageHeader
        title="Patients"
        description="Patients under pseudonymous codes, newest first, with their latest predicted risk. No names or identifiers are stored."
      />
      <PatientsView />
    </>
  )
}
