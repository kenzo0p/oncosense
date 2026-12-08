import type { Metadata } from "next"
import { Suspense } from "react"

import { CtJobView } from "@/components/ct/ct-job-view"
import { PageHeader } from "@/components/page-header"
import { CardSkeleton } from "@/components/states"

export const metadata: Metadata = { title: "CT analysis" }

async function Job({ params }: { params: PageProps<"/ct/[jobId]">["params"] }) {
  const { jobId } = await params
  return <CtJobView key={jobId} jobId={jobId} />
}

export default function CtJobPage({ params }: PageProps<"/ct/[jobId]">) {
  return (
    <>
      <PageHeader
        title="CT analysis"
        description="Progress of the scan's analysis, then the patient's CT score, each nodule's probability and the slices with the model's Grad-CAM heatmap."
      />
      <Suspense fallback={<CardSkeleton lines={4} />}>
        <Job params={params} />
      </Suspense>
    </>
  )
}
