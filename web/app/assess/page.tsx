import type { Metadata } from "next"
import { Suspense } from "react"

import { PageHeader } from "@/components/page-header"
import { CardSkeleton } from "@/components/states"
import { AssessView } from "@/components/views/assess-view"

export const metadata: Metadata = { title: "New assessment" }

export default function AssessPage() {
  return (
    <>
      <PageHeader
        title="New assessment"
        description="Predicted lung cancer risk from clinical details, optionally fused with a CT score. Each assessment is saved to the patient's record under their pseudonymous code."
      />
      <Suspense fallback={<CardSkeleton lines={8} />}>
        <AssessView />
      </Suspense>
    </>
  )
}
