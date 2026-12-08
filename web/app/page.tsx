import { ClipboardPlus, ScanLine } from "lucide-react"
import Link from "next/link"

import { PageHeader } from "@/components/page-header"
import { Button } from "@/components/ui/button"
import { DashboardView } from "@/components/views/dashboard-view"

export default function DashboardPage() {
  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Patients, assessments and CT analyses recorded by this API. Probabilities come from research models; they are not diagnoses."
        actions={
          <>
            <Button asChild variant="outline">
              <Link href="/ct">
                <ScanLine aria-hidden /> CT analysis
              </Link>
            </Button>
            <Button asChild>
              <Link href="/assessments/new">
                <ClipboardPlus aria-hidden /> New assessment
              </Link>
            </Button>
          </>
        }
      />
      <DashboardView />
    </>
  )
}
