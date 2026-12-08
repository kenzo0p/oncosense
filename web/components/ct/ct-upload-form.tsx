"use client"

import { zodResolver } from "@hookform/resolvers/zod"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { LoaderCircle, Plus, Trash2, Upload, X } from "lucide-react"
import { useRouter } from "next/navigation"
import { useMemo, useRef, useState } from "react"
import { Controller, useFieldArray, useForm, type Resolver } from "react-hook-form"
import { toast } from "sonner"

import { ScanDropzone } from "@/components/ct/scan-dropzone"
import { QueryError } from "@/components/states"
import { Button } from "@/components/ui/button"
import {
  Card,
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
import {
  Select,
  SelectContent,
  SelectItem,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { api, type ServedModels } from "@/lib/api/endpoints"
import { ctJobQuery, patientsQuery, recordKeys } from "@/lib/api/queries"
import {
  buildCtSchema,
  checkScanFiles,
  ctUploadForm,
  EMPTY_NODULE,
  mergeScanFiles,
  type CtFormValues,
} from "@/lib/ct-form"
import { cn } from "@/lib/utils"

const NEW_PATIENT = "__new__"
const DEFAULT_FORMATS = [".nii.gz", ".nii", ".nrrd", ".mha", ".zip", ".mhd + .raw"]

/** Choose an existing patient, or "New patient" with a code typed in. */
function PatientSelector({
  value,
  onChange,
  onBlur,
  invalid,
}: {
  value: string
  onChange: (code: string) => void
  onBlur: () => void
  invalid: boolean
}) {
  const patients = useQuery(patientsQuery({ limit: 500 }))
  const codes = useMemo(() => patients.data?.items.map((p) => p.code) ?? [], [patients.data])
  const known = codes.includes(value.trim())
  const [creating, setCreating] = useState(false)
  // A code that is not in the (loaded) list is a new patient's.
  const unknown = value.trim() !== "" && !known && !patients.isPending
  const mode = creating || unknown ? NEW_PATIENT : value

  return (
    <div className="space-y-2">
      <Select
        value={mode === "" ? undefined : mode}
        onValueChange={(v) => {
          if (v === NEW_PATIENT) {
            setCreating(true)
            if (known) onChange("")
          } else {
            setCreating(false)
            onChange(v)
          }
        }}
      >
        <SelectTrigger
          id="ct-patient"
          className="w-full"
          aria-invalid={(invalid && mode !== NEW_PATIENT) || undefined}
          onBlur={onBlur}
        >
          <SelectValue
            placeholder={patients.isPending ? "Loading patients…" : "Choose a patient"}
          />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={NEW_PATIENT}>New patient…</SelectItem>
          {codes.length > 0 && <SelectSeparator />}
          {codes.map((code) => (
            <SelectItem key={code} value={code}>
              {code}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {mode === NEW_PATIENT && (
        <Input
          aria-label="New patient code"
          autoComplete="off"
          spellCheck={false}
          placeholder="e.g. P-0042"
          value={value}
          aria-invalid={invalid || undefined}
          onChange={(e) => onChange(e.target.value)}
          onBlur={onBlur}
        />
      )}
      {patients.isError && (
        <p className="text-xs text-muted-foreground">
          The patient list could not be loaded; type a code with &ldquo;New patient&rdquo;. An
          existing code still adds the scan to that patient.
        </p>
      )}
    </div>
  )
}

export function CtUploadForm({
  models,
  patientCode,
}: {
  models: ServedModels
  patientCode: string | null
}) {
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
  const formats = nodule?.upload?.formats ?? DEFAULT_FORMATS
  const maxMb = nodule?.upload?.max_upload_mb ?? null
  const [files, setFiles] = useState<File[]>([])
  const [showFileError, setShowFileError] = useState(false)
  const [sent, setSent] = useState(0)
  const abort = useRef<AbortController | null>(null)
  const check = files.length > 0 ? checkScanFiles(files, { formats, maxMb }) : null
  const fileProblem =
    check && !check.ok ? check.message : files.length === 0 ? "Add the scan file(s)" : null

  const upload = useMutation({
    mutationFn: (values: CtFormValues) => {
      abort.current = new AbortController()
      setSent(0)
      return api.uploadCT(ctUploadForm(values, files), {
        onProgress: setSent,
        signal: abort.current.signal,
      })
    },
    onSuccess: (job) => {
      toast.success(`CT scan uploaded for ${job.patient_code}: analysis started`)
      for (const key of recordKeys) void queryClient.invalidateQueries({ queryKey: key })
      queryClient.setQueryData(ctJobQuery(job.job_id).queryKey, job)
      router.push(`/ct/${job.job_id}`)
    },
    onSettled: () => {
      abort.current = null
    },
  })
  const cancelled = upload.error instanceof DOMException && upload.error.name === "AbortError"

  const errors = form.formState.errors
  const nodulesError =
    errors.nodules?.root ?? (errors.nodules?.message ? errors.nodules : undefined)
  const busy = upload.isPending || upload.isSuccess // success: navigating away
  const pct = Math.round(sent * 100)

  return (
    <form
      noValidate
      onSubmit={(event) => {
        setShowFileError(true)
        void form.handleSubmit((values) => {
          if (fileProblem === null) upload.mutate(values)
        })(event)
      }}
    >
      <Card>
        <CardHeader>
          <CardTitle>Upload a CT scan</CardTitle>
          <CardDescription>
            The scan is analysed in the background and the next page follows its progress. The
            uploaded files are deleted once the analysis has run; only the results are kept, on the
            API host, never in reports.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <FieldGroup>
            <Field data-invalid={!!errors.patientCode || undefined}>
              <FieldLabel htmlFor="ct-patient">Patient</FieldLabel>
              <Controller
                control={form.control}
                name="patientCode"
                render={({ field }) => (
                  <PatientSelector
                    value={field.value}
                    onChange={field.onChange}
                    onBlur={field.onBlur}
                    invalid={!!errors.patientCode}
                  />
                )}
              />
              {errors.patientCode ? (
                <FieldError errors={[errors.patientCode]} />
              ) : (
                <FieldDescription>
                  Patients are listed by their pseudonymous code. A new code creates a patient.
                </FieldDescription>
              )}
            </Field>

            <Field data-invalid={(showFileError && !!fileProblem) || undefined}>
              <FieldLabel>Scan</FieldLabel>
              <ScanDropzone
                files={files}
                formats={formats}
                check={check}
                invalid={showFileError && !!fileProblem}
                disabled={busy}
                onAdd={(added) =>
                  setFiles((current) => mergeScanFiles(current, added, { formats, maxMb }))
                }
                onClear={() => setFiles([])}
              />
              {showFileError && files.length === 0 ? (
                <FieldError>Add the scan file(s)</FieldError>
              ) : (
                <FieldDescription>
                  {maxMb !== null ? `At most ${maxMb} MB in all. ` : ""}
                  {nodule?.upload?.zip ? `A .zip holds ${nodule.upload.zip}.` : ""}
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

          {upload.isPending && (
            <div className="mt-6 space-y-2" aria-live="polite">
              <div className="flex justify-between text-sm">
                <span>
                  {pct < 100 ? "Uploading the scan…" : "Uploaded; starting the analysis…"}
                </span>
                <span className="text-muted-foreground tabular-nums">{pct}%</span>
              </div>
              <Progress value={pct} aria-label="Upload progress" />
            </div>
          )}
          {upload.isError &&
            (cancelled ? (
              <p className="mt-6 text-sm text-muted-foreground">The upload was cancelled.</p>
            ) : (
              <QueryError error={upload.error} title="The scan was not uploaded" className="mt-6" />
            ))}
        </CardContent>
        <CardFooter className="justify-end gap-2 border-t">
          {upload.isPending && (
            <Button type="button" variant="ghost" onClick={() => abort.current?.abort()}>
              <X aria-hidden /> Cancel
            </Button>
          )}
          <Button type="submit" disabled={busy}>
            {busy ? <LoaderCircle className="animate-spin" aria-hidden /> : <Upload aria-hidden />}
            {busy ? "Uploading…" : "Upload and analyse"}
          </Button>
        </CardFooter>
      </Card>
    </form>
  )
}
