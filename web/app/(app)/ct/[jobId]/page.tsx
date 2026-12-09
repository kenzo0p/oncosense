import type { Metadata } from "next"
import { Suspense } from "react"

import { CtJobView } from "@/components/ct/ct-job-view"
import { CtWorkspace } from "@/components/ct/ct-workspace"
import { Skeleton } from "@/components/ui/skeleton"

export const metadata: Metadata = { title: "CT analysis" }

async function Job({ params }: { params: PageProps<"/ct/[jobId]">["params"] }) {
  const { jobId } = await params
  return <CtJobView key={jobId} jobId={jobId} />
}

export default function CtJobPage({ params }: PageProps<"/ct/[jobId]">) {
  return (
    <CtWorkspace
      title="CT analysis"
      description="The scan's progress, then the patient's CT score, each nodule's probability and its slices with the model's Grad-CAM heatmap."
    >
      <Suspense fallback={<Skeleton className="h-[28rem] rounded-xl" />}>
        <Job params={params} />
      </Suspense>
    </CtWorkspace>
  )
}
