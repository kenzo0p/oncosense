"use client"

import { useQuery } from "@tanstack/react-query"
import { CircleX, ClipboardPlus, FileQuestion, ScanLine, Upload } from "lucide-react"
import Link from "next/link"
import { useState } from "react"

import { JobStepper } from "@/components/ct/job-stepper"
import { NoduleTable } from "@/components/ct/nodule-table"
import { SliceViewer } from "@/components/ct/slice-viewer"
import { CardSkeleton, EmptyState, QueryError } from "@/components/states"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Progress } from "@/components/ui/progress"
import { isApiError } from "@/lib/api/client"
import { ctJobQuery, isJobFinished } from "@/lib/api/queries"
import { jobSteps } from "@/lib/ct-job"
import { formatDateTime, formatPercent, humanize } from "@/lib/format"

import { JobStatusBadge } from "./job-status-badge"

export const JOB_ID = /^[0-9a-f]{32}$/

const STAGE_LABEL: Record<string, string> = {
  ctnodule: "3D nodule malignancy model",
  ct: "Whole-scan CT model",
}

/** One CT job: polled every 2 s until done or failed, then its score, nodules and slices. */
export function CtJobView({ jobId }: { jobId: string }) {
  const job = useQuery({ ...ctJobQuery(jobId), enabled: JOB_ID.test(jobId) })
  const [selected, setSelected] = useState<number | null>(null)

  if (!JOB_ID.test(jobId)) {
    return (
      <EmptyState
        icon={FileQuestion}
        title="That is not a CT job id"
        description="Job ids are 32 hexadecimal characters, as the upload returns them."
        action={{ label: "Upload a scan", href: "/ct", icon: Upload }}
      />
    )
  }
  if (job.isPending) {
    return (
      <div className="space-y-6">
        <CardSkeleton lines={3} />
        <CardSkeleton lines={4} />
      </div>
    )
  }
  if (job.isError) {
    if (isApiError(job.error) && job.error.status === 404) {
      return (
        <EmptyState
          icon={FileQuestion}
          title="No CT job with that id"
          description="It may belong to another API database. Upload the scan again, or open it from the patient's record."
          action={{ label: "Upload a scan", href: "/ct", icon: Upload }}
        />
      )
    }
    return (
      <QueryError
        error={job.error}
        title="Could not load this CT job"
        onRetry={() => job.refetch()}
      />
    )
  }

  const j = job.data
  const finished = isJobFinished(j)
  const pct = Math.round(j.progress * 100)
  const steps = jobSteps(j)
  const notes = [...new Set(steps.map((s) => s.note).filter((n): n is string => !!n))]
  const nodules = j.nodules ?? []
  const shown = selected ?? nodules[0]?.id ?? null
  const top = nodules.reduce<(typeof nodules)[number] | null>(
    (best, n) => (best === null || n.malignancy_prob > best.malignancy_prob ? n : best),
    null
  )

  return (
    <div className="space-y-6">
      {j.status === "done" && (
        <Card>
          <CardHeader>
            <CardDescription>Patient CT score</CardDescription>
            <CardTitle className="text-4xl font-semibold tabular-nums">
              {formatPercent(j.patient_ct_score)}
            </CardTitle>
            <CardAction>
              <Button asChild size="sm">
                <Link
                  href={`/assessments/new?patient=${encodeURIComponent(j.patient_code)}&ct_job=${j.job_id}`}
                >
                  <ClipboardPlus aria-hidden /> Use in an assessment
                </Link>
              </Button>
            </CardAction>
          </CardHeader>
          <CardContent>
            <dl className="grid gap-4 text-sm sm:grid-cols-4">
              <div>
                <dt className="text-xs text-muted-foreground">How it is computed</dt>
                <dd className="font-medium">
                  {j.patient_score_rule ? humanize(j.patient_score_rule) : "—"}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">Nodules scored</dt>
                <dd className="font-medium">
                  {nodules.length}
                  {top && nodules.length > 1 && (
                    <span className="text-muted-foreground"> (highest: nodule {top.id})</span>
                  )}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">Model</dt>
                <dd className="font-medium">{STAGE_LABEL[j.stage ?? ""] ?? j.stage ?? "—"}</dd>
                {j.run && <dd className="truncate text-xs text-muted-foreground">{j.run}</dd>}
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">Finished</dt>
                <dd className="font-medium">{formatDateTime(j.updated_at)}</dd>
              </div>
            </dl>
            <p className="mt-4 text-xs text-muted-foreground">
              A CT score is a model probability for research, not a finding. {j.disclaimer}
            </p>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardDescription>
            <Link
              href={`/patients/${j.patient_id}`}
              className="font-medium text-foreground underline-offset-4 hover:underline"
            >
              {j.patient_code}
            </Link>{" "}
            · uploaded {formatDateTime(j.created_at)}
          </CardDescription>
          <CardTitle className="flex items-center gap-2">
            Analysis <JobStatusBadge status={j.status} />
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-6">
          <JobStepper steps={steps} />
          {!finished && (
            <div className="space-y-2" aria-live="polite">
              <div className="flex justify-between text-sm">
                <span>
                  {j.status === "queued" ? "Waiting for the CT worker…" : "Analysing the scan…"}
                </span>
                <span className="text-muted-foreground tabular-nums">{pct}%</span>
              </div>
              <Progress value={pct} aria-label="Analysis progress" />
              <p className="text-xs text-muted-foreground">
                Checked every 2 seconds. You can leave this page; the analysis carries on and is
                listed in the patient&apos;s record.
              </p>
            </div>
          )}
          {notes.length > 0 && (
            <ul className="space-y-1 text-xs text-muted-foreground">
              {notes.map((n) => (
                <li key={n}>{n}.</li>
              ))}
            </ul>
          )}
          {j.status === "failed" && (
            <Alert variant="destructive">
              <CircleX aria-hidden />
              <AlertTitle>The analysis failed</AlertTitle>
              <AlertDescription>{j.error ?? "No reason was recorded."}</AlertDescription>
            </Alert>
          )}
          {!finished && (
            <p className="text-xs text-muted-foreground">
              A CT score is a model probability for research, not a finding. {j.disclaimer}
            </p>
          )}
        </CardContent>
      </Card>

      {j.status === "done" && nodules.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Nodules</CardTitle>
            <CardDescription>
              Each nodule centre the scan was scored at.
              {j.slices_available && " Select a row to show its slices below."} The shade of each
              badge follows its probability; no cut-offs are set.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <NoduleTable
              nodules={nodules}
              selectable={j.slices_available}
              selected={shown}
              onSelect={setSelected}
            />
          </CardContent>
        </Card>
      )}

      {j.status === "done" && j.slices_available && shown !== null && (
        <SliceViewer jobId={j.job_id} nodule={shown} />
      )}
      {j.status === "done" && !j.slices_available && (
        <Alert>
          <ScanLine aria-hidden />
          <AlertTitle>No slices to show</AlertTitle>
          <AlertDescription>
            This scan was scored by the whole-scan model, which has no nodule patches.
          </AlertDescription>
        </Alert>
      )}
    </div>
  )
}
