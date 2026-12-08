"use client"

import { useQuery } from "@tanstack/react-query"
import { FileWarning } from "lucide-react"
import { useSearchParams } from "next/navigation"

import { IntakeForm } from "@/components/assessment/intake-form"
import { CardSkeleton, EmptyState, QueryError } from "@/components/states"
import { modelsQuery } from "@/lib/api/queries"

/** `/assessments/new`. Reads `?patient=` and `?ct_job=`: render inside a Suspense boundary. */
export function NewAssessmentView() {
  const params = useSearchParams()
  const models = useQuery(modelsQuery())

  if (models.isPending) return <CardSkeleton lines={8} />
  if (models.isError) {
    return (
      <QueryError
        error={models.error}
        title="Could not load the served models"
        onRetry={() => models.refetch()}
      />
    )
  }
  const clinical = models.data.clinical
  if (!clinical) {
    return (
      <EmptyState
        icon={FileWarning}
        title="No clinical model is served"
        description={`${models.data.clinicalReason ?? "Not served"}. Set serving.clinical_run in the serving config and restart the API.`}
        action={{ label: "See served models", href: "/about" }}
      />
    )
  }
  return (
    <div className="max-w-4xl">
      <IntakeForm
        model={clinical}
        prefill={{ patientCode: params.get("patient"), ctJobId: params.get("ct_job") }}
      />
    </div>
  )
}
