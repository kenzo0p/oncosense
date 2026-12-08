import type { Metadata } from "next"
import { Suspense } from "react"

import { PageHeader } from "@/components/page-header"
import { CardSkeleton } from "@/components/states"
import { NewAssessmentView } from "@/components/views/new-assessment-view"

export const metadata: Metadata = { title: "New assessment" }

export default function NewAssessmentPage() {
  return (
    <>
      <PageHeader
        title="New assessment"
        description="Predicted lung cancer risk from clinical details, in three steps. Each assessment is saved to the patient's record under their pseudonymous code."
      />
      <Suspense fallback={<CardSkeleton lines={8} />}>
        <NewAssessmentView />
      </Suspense>
    </>
  )
}
