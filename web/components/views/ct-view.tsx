"use client"

import { useQuery } from "@tanstack/react-query"
import { ScanLine, UserRound } from "lucide-react"
import { useRouter, useSearchParams } from "next/navigation"
import { useEffect } from "react"

import { JOB_ID } from "@/components/ct/ct-job-view"
import { CtUploadForm } from "@/components/ct/ct-upload-form"
import { CardSkeleton, EmptyState, QueryError } from "@/components/states"
import { modelsQuery } from "@/lib/api/queries"

/**
 * The upload page. Reads `?patient=` (preselects the patient) and forwards the old
 * `?job=` links to `/ct/[jobId]`: render inside a Suspense boundary.
 */
export function CtView() {
  const params = useSearchParams()
  const router = useRouter()
  const jobId = params.get("job")
  const models = useQuery(modelsQuery())

  useEffect(() => {
    if (jobId !== null && JOB_ID.test(jobId)) router.replace(`/ct/${jobId}`)
  }, [jobId, router])

  if (jobId !== null && JOB_ID.test(jobId)) return <CardSkeleton lines={3} />
  if (models.isPending) return <CardSkeleton lines={6} />
  if (models.isError) {
    return (
      <QueryError
        error={models.error}
        title="Could not load the served models"
        onRetry={() => models.refetch()}
      />
    )
  }
  if (models.data.ctReason) {
    return (
      <EmptyState
        icon={ScanLine}
        title="No CT model is served"
        description={`${models.data.ctReason}. Set serving.ctnodule_run or serving.ct_run in the serving config and restart the API.`}
        action={{ label: "See served models", href: "/about" }}
      />
    )
  }
  return (
    <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <CtUploadForm models={models.data} patientCode={params.get("patient")} />
      <EmptyState
        icon={UserRound}
        title="Earlier analyses"
        description="Each patient's CT analyses are listed in their record, with links back to the results."
        action={{ label: "Patients", href: "/patients" }}
      />
    </div>
  )
}
