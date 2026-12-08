import type { Metadata } from "next"
import { Suspense } from "react"

import { PageHeader } from "@/components/page-header"
import { CardSkeleton } from "@/components/states"
import { CtView } from "@/components/views/ct-view"

export const metadata: Metadata = { title: "CT analysis" }

export default function CtPage() {
  return (
    <>
      <PageHeader
        title="CT analysis"
        description="Score a chest CT scan with the served CT model: per nodule with Grad-CAM slices, or the whole scan. The patient's CT score can then be fused with their clinical risk."
      />
      <Suspense fallback={<CardSkeleton lines={6} />}>
        <CtView />
      </Suspense>
    </>
  )
}
