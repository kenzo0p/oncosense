import type { Metadata } from "next"
import { notFound } from "next/navigation"
import { Suspense } from "react"

import { CardSkeleton } from "@/components/states"
import { AssessmentResultView } from "@/components/views/assessment-result-view"

export const metadata: Metadata = { title: "Assessment" }

async function Assessment({ params }: { params: PageProps<"/assessments/[id]">["params"] }) {
  const { id } = await params
  const n = Number(id)
  if (!Number.isInteger(n) || n < 1) notFound()
  return <AssessmentResultView id={n} />
}

export default function AssessmentPage({ params }: PageProps<"/assessments/[id]">) {
  return (
    <Suspense fallback={<CardSkeleton chart />}>
      <Assessment params={params} />
    </Suspense>
  )
}
