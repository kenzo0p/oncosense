import type { Metadata } from "next"

import { PageHeader } from "@/components/page-header"
import { PerformanceView } from "@/components/views/performance-view"

export const metadata: Metadata = { title: "Model performance" }

export default function PerformancePage() {
  return (
    <>
      <PageHeader
        title="Model performance"
        description="Each served model on its held-out test patients (a patient-level split shared by every stage): AUC with its 95% bootstrap confidence interval, Brier score, ROC curve and calibration."
      />
      <PerformanceView />
    </>
  )
}
