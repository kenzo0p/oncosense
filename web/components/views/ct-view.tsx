"use client"

import { zodResolver } from "@hookform/resolvers/zod"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import {
  CircleCheck,
  CircleX,
  ClipboardPlus,
  Clock,
  FileScan,
  LoaderCircle,
  Plus,
  ScanLine,
  Trash2,
  Upload,
  UserRound,
} from "lucide-react"
import Link from "next/link"
import { useRouter, useSearchParams } from "next/navigation"
import { useMemo, useState } from "react"
import { useFieldArray, useForm, type Resolver } from "react-hook-form"
import { toast } from "sonner"

import { CardSkeleton, EmptyState, QueryError } from "@/components/states"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import {
  Field,
  FieldDescription,
  FieldError,
  FieldGroup,
  FieldLabel,
  FieldLegend,
  FieldSet,
} from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Progress } from "@/components/ui/progress"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import {
  api,
  PLANES,
  type CTJob,
  type JobStatus,
  type Plane,
  type ServedModels,
} from "@/lib/api/endpoints"
import {
  ctJobQuery,
  ctSlicesQuery,
  isJobFinished,
  modelsQuery,
  patientsQuery,
  recordKeys,
} from "@/lib/api/queries"
import {
  acceptAttribute,
  buildCtSchema,
  ctUploadForm,
  EMPTY_NODULE,
  totalMegabytes,
  type CtFormValues,
} from "@/lib/ct-form"
import { formatDateTime, formatPercent, humanize } from "@/lib/format"
import { cn } from "@/lib/utils"

const JOB_ID = /^[0-9a-f]{32}$/
const STAGE_LABEL: Record<string, string> = {
  ctnodule: "3D nodule malignancy model",
  ct: "Whole-scan CT model",
}

// ------------------------------------------------------------------ upload

function UploadForm({ models, patientCode }: { models: ServedModels; patientCode: string | null }) {
  const router = useRouter()
  const queryClient = useQueryClient()
  const nodule = models.ctnodule
  const maxNodules = nodule?.nodules?.max_nodules ?? 10
  const nodulesRequired = !models.wholeScan
  const schema = useMemo(
    () => buildCtSchema({ maxNodules, nodulesRequired }),
    [maxNodules, nodulesRequired]
  )
  const form = useForm<CtFormValues>({
    resolver: zodResolver(schema) as Resolver<CtFormValues>,
    defaultValues: { patientCode: patientCode ?? "", nodules: nodule ? [{ ...EMPTY_NODULE }] : [] },
    mode: "onTouched",
  })
  const rows = useFieldArray({ control: form.control, name: "nodules" })
  const [files, setFiles] = useState<File[]>([])
  const [fileError, setFileError] = useState<string | null>(null)
  const patients = useQuery(patientsQuery({ limit: 500 }))
  const formats = nodule?.upload?.formats ?? [
    ".nii.gz",
    ".nii",
    ".nrrd",
    ".mha",
    ".zip",
    ".mhd + .raw",
  ]
  const maxMb = nodule?.upload?.max_upload_mb ?? null

  const upload = useMutation({
    mutationFn: (values: CtFormValues) => api.uploadCT(ctUploadForm(values, files)),
    onSuccess: (job) => {
      toast.success(`CT scan uploaded for ${job.patient_code}: analysis started`)
      for (const key of recordKeys) void queryClient.invalidateQueries({ queryKey: key })
      queryClient.setQueryData(ctJobQuery(job.job_id).queryKey, job)
      router.push(`/ct?job=${job.job_id}`)
    },
  })

  function checkFiles(): boolean {
    let problem: string | null = null
    if (files.length === 0) problem = "Choose the scan file(s) to upload"
    else if (maxMb !== null && totalMegabytes(files) > maxMb) {
      problem = `The files add up to ${totalMegabytes(files).toFixed(0)} MB; the API takes at most ${maxMb} MB`
    }
    setFileError(problem)
    return problem === null
  }

  const errors = form.formState.errors
  const nodulesError =
    errors.nodules?.root ?? (errors.nodules?.message ? errors.nodules : undefined)

  return (
    <form
      noValidate
      onSubmit={(event) => {
        const filesOk = checkFiles()
        void form.handleSubmit((values) => filesOk && upload.mutate(values))(event)
      }}
    >
      <Card>
        <CardHeader>
          <CardTitle>Upload a CT scan</CardTitle>
          <CardDescription>
            The scan is analysed in the background; this page follows its progress. Uploads are kept
            with the job on the API host, never in reports.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <FieldGroup>
            <Field data-invalid={!!errors.patientCode || undefined}>
              <FieldLabel htmlFor="ct-patient">Patient code</FieldLabel>
              <Input
                id="ct-patient"
                list="ct-patient-codes"
                autoComplete="off"
                spellCheck={false}
                placeholder="e.g. P-0042"
                aria-invalid={!!errors.patientCode || undefined}
                {...form.register("patientCode")}
              />
              <datalist id="ct-patient-codes">
                {patients.data?.items.map((p) => (
                  <option key={p.id} value={p.code} />
                ))}
              </datalist>
              {errors.patientCode ? (
                <FieldError errors={[errors.patientCode]} />
              ) : (
                <FieldDescription>
                  An existing code adds the scan to that patient; a new code creates one.
                </FieldDescription>
              )}
            </Field>

            <Field data-invalid={!!fileError || undefined}>
              <FieldLabel htmlFor="ct-files">Scan file(s)</FieldLabel>
              <Input
                id="ct-files"
                type="file"
                multiple
                accept={acceptAttribute(formats)}
                aria-invalid={!!fileError || undefined}
                onChange={(e) => {
                  setFiles(Array.from(e.target.files ?? []))
                  setFileError(null)
                }}
              />
              {fileError ? (
                <FieldError>{fileError}</FieldError>
              ) : (
                <FieldDescription>
                  {formats.join(", ")}
                  {nodule?.upload?.zip ? ` (a .zip holds ${nodule.upload.zip})` : ""}. Choose both
                  files of an .mhd + .raw pair{maxMb !== null ? `; at most ${maxMb} MB in all` : ""}
                  .
                  {files.length > 0 &&
                    ` Selected: ${files.length} file${files.length === 1 ? "" : "s"}, ${totalMegabytes(files).toFixed(1)} MB.`}
                </FieldDescription>
              )}
            </Field>

            {nodule && (
              <FieldSet>
                <FieldLegend>Nodules</FieldLegend>
                <FieldDescription>
                  Centres in {nodule.nodules?.coordinates ?? "world mm (x, y, z)"}; diameter
                  optional.{" "}
                  {models.wholeScan
                    ? "Leave none to score the whole scan instead."
                    : "At least one is needed (no whole-scan model is served)."}{" "}
                  The patient score is the{" "}
                  {nodule.nodules?.patient_score ?? "highest nodule probability"}.
                </FieldDescription>
                <div className="space-y-2">
                  {rows.fields.map((row, i) => {
                    const rowErrors = errors.nodules?.[i]
                    return (
                      <div
                        key={row.id}
                        className="grid grid-cols-[repeat(4,minmax(0,1fr))_auto] items-start gap-2"
                      >
                        {(["x", "y", "z", "diameter"] as const).map((axis) => (
                          <Field
                            key={axis}
                            data-invalid={!!rowErrors?.[axis] || undefined}
                            className="gap-1"
                          >
                            <Label
                              htmlFor={`nodule-${i}-${axis}`}
                              className={cn("text-xs", i > 0 && "sr-only")}
                            >
                              {axis === "diameter" ? "Diameter (mm)" : `${axis} (mm)`}
                              {i > 0 && `, nodule ${i + 1}`}
                            </Label>
                            <Input
                              id={`nodule-${i}-${axis}`}
                              inputMode="decimal"
                              placeholder={axis === "diameter" ? "Optional" : undefined}
                              aria-invalid={!!rowErrors?.[axis] || undefined}
                              {...form.register(`nodules.${i}.${axis}`)}
                            />
                            {rowErrors?.[axis] && (
                              <FieldError className="text-xs">
                                {rowErrors[axis]?.message}
                              </FieldError>
                            )}
                          </Field>
                        ))}
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          className={cn(i === 0 && "mt-5")}
                          aria-label={`Remove nodule ${i + 1}`}
                          onClick={() => rows.remove(i)}
                        >
                          <Trash2 aria-hidden />
                        </Button>
                      </div>
                    )
                  })}
                  {nodulesError?.message && <FieldError>{nodulesError.message}</FieldError>}
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    disabled={rows.fields.length >= maxNodules}
                    onClick={() => rows.append({ ...EMPTY_NODULE })}
                  >
                    <Plus aria-hidden /> Add nodule
                  </Button>
                </div>
              </FieldSet>
            )}
          </FieldGroup>
          {upload.isError && (
            <QueryError error={upload.error} title="The scan was not uploaded" className="mt-6" />
          )}
        </CardContent>
        <CardFooter className="justify-end border-t">
          <Button type="submit" disabled={upload.isPending}>
            {upload.isPending ? (
              <LoaderCircle className="animate-spin" aria-hidden />
            ) : (
              <Upload aria-hidden />
            )}
            {upload.isPending ? "Uploading…" : "Upload and analyse"}
          </Button>
        </CardFooter>
      </Card>
    </form>
  )
}

// ------------------------------------------------------------------ job status

const STATUS: Record<JobStatus, { label: string; icon: typeof Clock; className: string }> = {
  queued: { label: "Queued", icon: Clock, className: "" },
  running: { label: "Running", icon: LoaderCircle, className: "[&>svg]:animate-spin" },
  done: { label: "Done", icon: CircleCheck, className: "" },
  failed: { label: "Failed", icon: CircleX, className: "" },
}

export function JobStatusBadge({ status }: { status: JobStatus }) {
  const s = STATUS[status]
  return (
    <Badge
      variant={status === "failed" ? "destructive" : status === "done" ? "secondary" : "outline"}
      className={s.className}
    >
      <s.icon aria-hidden /> {s.label}
    </Badge>
  )
}

function NoduleTable({
  job,
  selected,
  onSelect,
}: {
  job: CTJob
  selected: number | null
  onSelect: (id: number) => void
}) {
  const nodules = job.nodules ?? []
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead className="w-10">#</TableHead>
          <TableHead>Centre x, y, z (mm)</TableHead>
          <TableHead className="hidden sm:table-cell">Diameter</TableHead>
          <TableHead>Malignancy probability</TableHead>
          {job.slices_available && <TableHead className="text-right">Slices</TableHead>}
        </TableRow>
      </TableHeader>
      <TableBody>
        {nodules.map((n) => (
          <TableRow key={n.id} data-state={selected === n.id ? "selected" : undefined}>
            <TableCell className="font-medium">{n.id}</TableCell>
            <TableCell className="tabular-nums">
              {n.x}, {n.y}, {n.z}
            </TableCell>
            <TableCell className="hidden tabular-nums sm:table-cell">
              {n.diameter_mm === null ? "—" : `${n.diameter_mm} mm`}
            </TableCell>
            <TableCell>
              <div className="flex items-center gap-2">
                <span className="w-14 font-semibold tabular-nums">
                  {formatPercent(n.malignancy_prob)}
                </span>
                <span
                  className="hidden h-1.5 w-24 overflow-hidden rounded-full bg-muted sm:block"
                  aria-hidden
                >
                  <span
                    className="block h-full rounded-full bg-primary"
                    style={{ width: `${Math.max(2, n.malignancy_prob * 100)}%` }}
                  />
                </span>
              </div>
            </TableCell>
            {job.slices_available && (
              <TableCell className="text-right">
                <Button
                  size="sm"
                  variant={selected === n.id ? "secondary" : "ghost"}
                  aria-pressed={selected === n.id}
                  onClick={() => onSelect(n.id)}
                >
                  {selected === n.id ? "Showing" : "Show"}
                </Button>
              </TableCell>
            )}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

// ------------------------------------------------------------------ slice viewer

function SliceStack({ jobId, nodule, plane }: { jobId: string; nodule: number; plane: Plane }) {
  const slices = useQuery(ctSlicesQuery(jobId, nodule, plane))
  const [index, setIndex] = useState<number | null>(null)
  const [opacity, setOpacity] = useState(55)

  if (slices.isPending) {
    return (
      <div
        className="grid gap-4 md:grid-cols-[auto_minmax(0,1fr)]"
        aria-busy="true"
        aria-label="Loading slices"
      >
        <Skeleton className="aspect-square w-full max-w-96 md:w-96" />
        <div className="space-y-3">
          <Skeleton className="h-4 w-40" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-3/4" />
        </div>
      </div>
    )
  }
  if (slices.isError) {
    return (
      <QueryError
        error={slices.error}
        title="Could not load the slices"
        onRetry={() => slices.refetch()}
      />
    )
  }
  const s = slices.data
  const current = Math.min(index ?? s.centre_index, s.n_slices - 1)
  return (
    <div className="grid gap-6 md:grid-cols-[auto_minmax(0,1fr)]">
      <figure className="space-y-2">
        <div
          className="relative w-full max-w-96 overflow-hidden rounded-lg border bg-black md:w-96"
          style={{ aspectRatio: `${s.width} / ${s.height}` }}
        >
          {/* eslint-disable-next-line @next/next/no-img-element -- base64 PNG from the API */}
          <img
            src={`data:image/png;base64,${s.slices[current]}`}
            alt={`${humanize(plane)} slice ${current + 1} of ${s.n_slices}, nodule ${nodule}`}
            className="pixelated absolute inset-0 size-full"
          />
          {/* eslint-disable-next-line @next/next/no-img-element -- base64 PNG from the API */}
          <img
            src={`data:image/png;base64,${s.heatmaps[current]}`}
            alt=""
            aria-hidden
            className="pixelated absolute inset-0 size-full"
            style={{ opacity: opacity / 100 }}
          />
        </div>
        <figcaption className="text-xs text-muted-foreground">
          {humanize(plane)} slice {current + 1} of {s.n_slices}
          {s.voxel_mm !== null && ` · ${s.voxel_mm} mm voxels`} · {s.orientation}
        </figcaption>
      </figure>
      <div className="space-y-6">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <Label htmlFor="slice-index">Slice</Label>
            <span className="text-sm text-muted-foreground tabular-nums">
              {current + 1} / {s.n_slices}
            </span>
          </div>
          <Slider
            id="slice-index"
            min={0}
            max={s.n_slices - 1}
            step={1}
            value={[current]}
            onValueChange={([v]) => setIndex(v)}
            aria-label="Slice"
          />
          <Button
            variant="link"
            size="sm"
            className="h-auto px-0"
            onClick={() => setIndex(s.centre_index)}
          >
            Back to the nodule centre
          </Button>
        </div>
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <Label htmlFor="heatmap-opacity">Grad-CAM overlay</Label>
            <span className="text-sm text-muted-foreground tabular-nums">{opacity}%</span>
          </div>
          <Slider
            id="heatmap-opacity"
            min={0}
            max={100}
            step={5}
            value={[opacity]}
            onValueChange={([v]) => setOpacity(v)}
            aria-label="Grad-CAM overlay opacity"
          />
          <div className="space-y-1">
            <div
              aria-hidden
              className="h-2 w-full max-w-64 rounded-full"
              style={{
                background:
                  "linear-gradient(to right, #000004, #420a68, #932667, #dd513a, #fca50a, #fcffa4)",
              }}
            />
            <div className="flex max-w-64 justify-between text-xs text-muted-foreground">
              <span>Low weight</span>
              <span>High weight</span>
            </div>
          </div>
        </div>
        <p className="text-xs text-muted-foreground">{s.interpretation}</p>
      </div>
    </div>
  )
}

function SliceViewer({ job, nodule }: { job: CTJob; nodule: number }) {
  const [plane, setPlane] = useState<Plane>("axial")
  return (
    <Card>
      <CardHeader>
        <CardTitle>Nodule {nodule}: patch and Grad-CAM</CardTitle>
        <CardDescription>
          The patch the model scored, slice by slice, with where it weighted its features.
        </CardDescription>
        <CardAction>
          <Tabs value={plane} onValueChange={(v) => setPlane(v as Plane)}>
            <TabsList aria-label="Plane">
              {PLANES.map((p) => (
                <TabsTrigger key={p} value={p}>
                  {humanize(p)}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
        </CardAction>
      </CardHeader>
      <CardContent>
        {/* A new nodule or plane starts at its centre slice. */}
        <SliceStack key={`${nodule}-${plane}`} jobId={job.job_id} nodule={nodule} plane={plane} />
      </CardContent>
    </Card>
  )
}

// ------------------------------------------------------------------ job view

function JobView({ jobId }: { jobId: string }) {
  const job = useQuery(ctJobQuery(jobId))
  const [selected, setSelected] = useState<number | null>(null)

  if (job.isPending) {
    return (
      <div className="space-y-6">
        <CardSkeleton lines={3} />
        <CardSkeleton lines={4} />
      </div>
    )
  }
  if (job.isError)
    return (
      <QueryError
        error={job.error}
        title="Could not load this CT job"
        onRetry={() => job.refetch()}
      />
    )
  const j = job.data
  const finished = isJobFinished(j)
  const pct = Math.round(j.progress * 100)
  const nodules = j.nodules ?? []
  const shown = selected ?? nodules[0]?.id ?? null
  return (
    <div className="space-y-6">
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
            CT analysis <JobStatusBadge status={j.status} />
          </CardTitle>
          <CardAction className="flex gap-2">
            {j.status === "done" && (
              <Button asChild size="sm">
                <Link
                  href={`/assessments/new?patient=${encodeURIComponent(j.patient_code)}&ct_job=${j.job_id}`}
                >
                  <ClipboardPlus aria-hidden /> Use in an assessment
                </Link>
              </Button>
            )}
          </CardAction>
        </CardHeader>
        <CardContent className="space-y-4">
          {!finished && (
            <div className="space-y-2" aria-live="polite">
              <div className="flex justify-between text-sm">
                <span>
                  {j.status === "queued" ? "Waiting for the CT worker…" : "Analysing the scan…"}
                </span>
                <span className="text-muted-foreground tabular-nums">{pct}%</span>
              </div>
              <Progress value={pct} aria-label="Analysis progress" />
            </div>
          )}
          {j.status === "failed" && (
            <Alert variant="destructive">
              <CircleX aria-hidden />
              <AlertTitle>The analysis failed</AlertTitle>
              <AlertDescription>{j.error ?? "No reason was recorded."}</AlertDescription>
            </Alert>
          )}
          {j.status === "done" && (
            <dl className="grid gap-4 sm:grid-cols-3">
              <div>
                <dt className="text-xs text-muted-foreground">Patient CT score</dt>
                <dd className="text-2xl font-semibold">{formatPercent(j.patient_ct_score)}</dd>
                {j.patient_score_rule && (
                  <dd className="text-xs text-muted-foreground">
                    {humanize(j.patient_score_rule)}
                  </dd>
                )}
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">Model</dt>
                <dd className="text-sm font-medium">
                  {STAGE_LABEL[j.stage ?? ""] ?? j.stage ?? "—"}
                </dd>
                {j.run && <dd className="truncate text-xs text-muted-foreground">{j.run}</dd>}
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">Finished</dt>
                <dd className="text-sm font-medium">{formatDateTime(j.updated_at)}</dd>
              </div>
            </dl>
          )}
          <p className="text-xs text-muted-foreground">
            A CT score is a model probability for research, not a finding. {j.disclaimer}
          </p>
        </CardContent>
      </Card>

      {j.status === "done" && nodules.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Nodules</CardTitle>
            <CardDescription>
              Each candidate the scan was scored at, with the model&apos;s probability.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <NoduleTable job={j} selected={shown} onSelect={setSelected} />
          </CardContent>
        </Card>
      )}

      {j.status === "done" && j.slices_available && shown !== null && (
        <SliceViewer job={j} nodule={shown} />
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

// ------------------------------------------------------------------ page body

/** Reads `?job=` and `?patient=`: render inside a Suspense boundary. */
export function CtView() {
  const params = useSearchParams()
  const jobId = params.get("job")
  const models = useQuery(modelsQuery())

  if (jobId !== null) {
    if (!JOB_ID.test(jobId)) {
      return (
        <EmptyState
          icon={FileScan}
          title="That is not a CT job id"
          description="Job ids are 32 hexadecimal characters, as the upload returns them."
          action={{ label: "Upload a scan", href: "/ct", icon: Upload }}
        />
      )
    }
    return <JobView key={jobId} jobId={jobId} />
  }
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
      <UploadForm models={models.data} patientCode={params.get("patient")} />
      <EmptyState
        icon={UserRound}
        title="Earlier analyses"
        description="Each patient's CT analyses are listed in their record, with links back to the results."
        action={{ label: "Patients", href: "/patients" }}
      />
    </div>
  )
}
