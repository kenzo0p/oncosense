"use client"

import { useQuery } from "@tanstack/react-query"
import { CircleX, ClipboardPlus, FileQuestion, ScanLine, Upload } from "lucide-react"
import Link from "next/link"
import { useState, type ReactNode } from "react"

import { JobStepper } from "@/components/ct/job-stepper"
import { NoduleTable } from "@/components/ct/nodule-table"
import { SliceViewer } from "@/components/ct/slice-viewer"
import { EmptyState, QueryError } from "@/components/states"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { Skeleton } from "@/components/ui/skeleton"
import { isApiError } from "@/lib/api/client"
import { ctJobQuery, isJobFinished } from "@/lib/api/queries"
import { jobSteps } from "@/lib/ct-job"
import { formatDateTime, formatPercent, humanize } from "@/lib/format"
import { cn } from "@/lib/utils"

import { JobStatusBadge } from "./job-status-badge"

export const JOB_ID = /^[0-9a-f]{32}$/

const STAGE_LABEL: Record<string, string> = {
  ctnodule: "3D nodule malignancy model",
  ct: "Whole-scan CT model",
}

/**
 * The workspace grid: job details and nodules on the left, the viewer in the middle,
 * its settings on the right (under the viewer below xl, everything stacked on phones).
 */
const GRID =
  "grid items-start gap-4 lg:grid-cols-[17rem_minmax(0,1fr)] xl:grid-cols-[17rem_minmax(0,1fr)_16rem] [&>aside]:lg:col-start-2 [&>aside]:xl:col-start-auto"

function Panel({
  title,
  children,
  className,
}: {
  title: string
  children: ReactNode
  className?: string
}) {
  return (
    <section className={cn("rounded-xl border bg-card", className)}>
      <h2 className="border-b px-4 py-3 text-sm font-semibold">{title}</h2>
      <div className="p-4">{children}</div>
    </section>
  )
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="min-w-0 text-right text-sm font-medium [overflow-wrap:anywhere]">
        {children}
      </dd>
    </div>
  )
}

/** The centre panel before there are slices to show. */
function ViewerPlaceholder({ children }: { children: ReactNode }) {
  return (
    <section className="flex min-h-80 flex-col items-center justify-center gap-3 rounded-xl border border-dashed bg-card/60 p-8 text-center lg:min-h-[28rem]">
      <ScanLine className="size-10 text-primary/70" aria-hidden />
      <div className="max-w-sm text-sm text-muted-foreground">{children}</div>
    </section>
  )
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
      <div className={GRID} aria-busy="true" aria-label="Loading the CT job">
        <Skeleton className="h-96 rounded-xl" />
        <Skeleton className="h-[28rem] rounded-xl" />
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
  const done = j.status === "done"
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
    <div className={GRID}>
      {/* Left: the job, its progress and its nodules. */}
      <div className="space-y-4 lg:row-span-2 xl:row-span-1">
        <Panel title="Job details">
          <dl className="divide-y divide-border/60">
            <Row label="Job ID">
              <span className="font-mono text-xs" title={j.job_id}>
                {j.job_id.slice(0, 8)}…
              </span>
            </Row>
            <Row label="Patient code">
              <Link
                href={`/patients/${j.patient_id}`}
                className="text-primary underline-offset-4 hover:underline"
              >
                {j.patient_code}
              </Link>
            </Row>
            <Row label="Status">
              <JobStatusBadge status={j.status} />
            </Row>
            {done && (
              <Row label="Patient CT score">
                <span className="text-base font-semibold text-primary tabular-nums">
                  {formatPercent(j.patient_ct_score)}
                </span>
              </Row>
            )}
            {done && (
              <Row label="Nodules detected">
                {nodules.length}
                {top && nodules.length > 1 && (
                  <span className="text-muted-foreground"> (highest: {top.id})</span>
                )}
              </Row>
            )}
            {done && (
              <Row label="Score rule">
                {j.patient_score_rule ? humanize(j.patient_score_rule) : "—"}
              </Row>
            )}
            <Row label="Model">{STAGE_LABEL[j.stage ?? ""] ?? j.stage ?? "—"}</Row>
            <Row label="Uploaded">{formatDateTime(j.created_at)}</Row>
            {finished && <Row label="Finished">{formatDateTime(j.updated_at)}</Row>}
          </dl>
          {done && (
            <Button asChild size="sm" className="mt-4 w-full">
              <Link
                href={`/assessments/new?patient=${encodeURIComponent(j.patient_code)}&ct_job=${j.job_id}`}
              >
                <ClipboardPlus aria-hidden /> Use in an assessment
              </Link>
            </Button>
          )}
        </Panel>

        {!done && (
          <Panel title="Processing">
            <div className="space-y-4">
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
            </div>
          </Panel>
        )}

        {done && nodules.length > 0 && (
          <Panel title="Nodule list">
            <div className="-mx-4 -my-4">
              <NoduleTable
                nodules={nodules}
                selectable={j.slices_available}
                selected={shown}
                onSelect={setSelected}
                compact
              />
            </div>
            <p className="mt-6 text-xs text-muted-foreground">
              {j.slices_available && "Select a nodule to view its slices. "}Scores are model
              probabilities, shaded by value; no cut-offs are set.
            </p>
          </Panel>
        )}

        <p className="px-1 text-xs text-muted-foreground">
          A CT score is a model probability for research, not a finding. {j.disclaimer}
        </p>
      </div>

      {/* Centre and right: the viewer and its settings. */}
      {done && j.slices_available && shown !== null ? (
        <SliceViewer jobId={j.job_id} nodule={shown} />
      ) : done && !j.slices_available ? (
        <ViewerPlaceholder>
          <p className="font-medium text-foreground">No slices to show</p>
          <p>This scan was scored by the whole-scan model, which has no nodule patches.</p>
        </ViewerPlaceholder>
      ) : done ? (
        <ViewerPlaceholder>No nodules were scored in this scan.</ViewerPlaceholder>
      ) : j.status === "failed" ? (
        <ViewerPlaceholder>No slices: the analysis failed.</ViewerPlaceholder>
      ) : (
        <ViewerPlaceholder>
          The slices and the Grad-CAM heatmap appear here when the analysis is done.
        </ViewerPlaceholder>
      )}
    </div>
  )
}
