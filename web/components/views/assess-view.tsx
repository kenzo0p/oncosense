"use client"

import { zodResolver } from "@hookform/resolvers/zod"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { ClipboardPlus, FileWarning, Info, LoaderCircle, ScanLine, UserRound } from "lucide-react"
import Link from "next/link"
import { useSearchParams } from "next/navigation"
import { useMemo, useState } from "react"
import { Controller, useForm, useWatch, type Resolver } from "react-hook-form"
import { toast } from "sonner"

import { ShapChart } from "@/components/charts"
import { DataItem } from "@/components/metric"
import { RiskBadge } from "@/components/risk-badge"
import { CardSkeleton, EmptyState, QueryError } from "@/components/states"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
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
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { api, type ClinicalAssessmentResponse, type ClinicalModel } from "@/lib/api/endpoints"
import { modelsQuery, patientQuery, patientsQuery, recordKeys } from "@/lib/api/queries"
import {
  asksPatientField,
  buildAssessmentSchema,
  CODE_RULE,
  defaultValues,
  NO_CT,
  PATIENT_CODE,
  toAssessmentRequest,
  UNKNOWN,
  type AssessmentFormValues,
} from "@/lib/assessment-form"
import { formatDateTime, formatPercent, humanize } from "@/lib/format"

// ------------------------------------------------------------------ CT job choice

function CtJobSelect({
  patientCode,
  value,
  onChange,
  invalid,
}: {
  patientCode: string
  value: string
  onChange: (value: string) => void
  invalid: boolean
}) {
  const patients = useQuery(patientsQuery({ limit: 500 }))
  const code = patientCode.trim()
  const match = PATIENT_CODE.test(code)
    ? patients.data?.items.find((p) => p.code === code)
    : undefined
  const detail = useQuery({ ...patientQuery(match?.id ?? -1), enabled: match !== undefined })
  const done = (detail.data?.ct_jobs ?? []).filter((j) => j.status === "done")

  let hint = "Enter an existing patient's code to choose one of their finished CT analyses."
  if (match && detail.isPending) hint = "Loading this patient's CT analyses…"
  else if (match && done.length === 0) hint = "This patient has no finished CT analysis yet."
  else if (match)
    hint = "The CT score is fused with the clinical risk when a fusion model is served."

  const options = [...done]
  if (value !== NO_CT && !options.some((j) => j.job_id === value)) {
    options.unshift({
      job_id: value,
      status: "done",
      progress: 1,
      created_at: "",
      stage: null,
      patient_ct_score: null,
    })
  }
  return (
    <Field data-invalid={invalid || undefined}>
      <FieldLabel htmlFor="ct-job">CT result (optional)</FieldLabel>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger id="ct-job" className="w-full" aria-invalid={invalid || undefined}>
          <SelectValue placeholder="No CT result" />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={NO_CT}>No CT result</SelectItem>
          {options.map((j) => (
            <SelectItem key={j.job_id} value={j.job_id}>
              {j.created_at ? formatDateTime(j.created_at) : `Job ${j.job_id.slice(0, 8)}…`}
              {j.patient_ct_score !== null && ` · CT score ${formatPercent(j.patient_ct_score)}`}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <FieldDescription>
        {hint}{" "}
        <Link
          href={code ? `/ct?patient=${encodeURIComponent(code)}` : "/ct"}
          className="underline underline-offset-4"
        >
          Upload a CT scan
        </Link>
      </FieldDescription>
    </Field>
  )
}

// ------------------------------------------------------------------ the form

function AssessmentForm({
  model,
  prefill,
  onResult,
}: {
  model: ClinicalModel
  prefill: { patientCode: string | null; ctJobId: string | null }
  onResult: (result: ClinicalAssessmentResponse) => void
}) {
  const queryClient = useQueryClient()
  const inputs = model.inputs
  const schema = useMemo(() => buildAssessmentSchema(inputs), [inputs])
  const form = useForm<AssessmentFormValues>({
    resolver: zodResolver(schema) as Resolver<AssessmentFormValues>,
    defaultValues: defaultValues(inputs, prefill),
    mode: "onTouched",
  })
  const patients = useQuery(patientsQuery({ limit: 500 }))
  const patientCode = useWatch({ control: form.control, name: "patientCode" })
  const existing = patients.data?.items.find((p) => p.code === patientCode.trim())

  const mutation = useMutation({
    mutationFn: (values: AssessmentFormValues) =>
      api.predictClinical(toAssessmentRequest(values, inputs)),
    onSuccess: (result) => {
      onResult(result)
      toast.success(`Assessment saved for ${result.assessment.patient_code}`)
      for (const key of recordKeys) void queryClient.invalidateQueries({ queryKey: key })
    },
  })

  const askAge = asksPatientField(inputs, "age")
  const askSex = asksPatientField(inputs, "sex")
  const errors = form.formState.errors

  return (
    <form onSubmit={form.handleSubmit((values) => mutation.mutate(values))} noValidate>
      <Card>
        <CardHeader>
          <CardTitle>Patient and clinical details</CardTitle>
          <CardDescription>
            Leave a value blank if it is unknown. The model ({model.model_type ?? "clinical model"})
            handles missing values as it was trained to.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <FieldGroup>
            <FieldSet>
              <FieldLegend>Patient</FieldLegend>
              <div className="grid gap-4 sm:grid-cols-3">
                <Field data-invalid={!!errors.patientCode || undefined} className="sm:col-span-3">
                  <FieldLabel htmlFor="patient-code">Patient code</FieldLabel>
                  <Input
                    id="patient-code"
                    list="patient-codes"
                    autoComplete="off"
                    spellCheck={false}
                    placeholder="e.g. P-0042"
                    aria-invalid={!!errors.patientCode || undefined}
                    {...form.register("patientCode")}
                  />
                  <datalist id="patient-codes">
                    {patients.data?.items.map((p) => (
                      <option key={p.id} value={p.code} />
                    ))}
                  </datalist>
                  {errors.patientCode ? (
                    <FieldError errors={[errors.patientCode]} />
                  ) : (
                    <FieldDescription>
                      {existing
                        ? `Existing patient: ${existing.n_assessments} earlier assessment${existing.n_assessments === 1 ? "" : "s"}.`
                        : `A new code creates a patient. ${CODE_RULE}.`}
                    </FieldDescription>
                  )}
                </Field>
                {askAge && (
                  <Field data-invalid={!!errors.age || undefined}>
                    <FieldLabel htmlFor="patient-age">Age (years)</FieldLabel>
                    <Input
                      id="patient-age"
                      inputMode="numeric"
                      placeholder="Optional"
                      aria-invalid={!!errors.age || undefined}
                      {...form.register("age")}
                    />
                    <FieldError errors={[errors.age]} />
                  </Field>
                )}
                {askSex && (
                  <Field>
                    <FieldLabel htmlFor="patient-sex">Sex</FieldLabel>
                    <Controller
                      control={form.control}
                      name="sex"
                      render={({ field }) => (
                        <Select value={field.value} onValueChange={field.onChange}>
                          <SelectTrigger id="patient-sex" className="w-full" onBlur={field.onBlur}>
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value={UNKNOWN}>Not recorded</SelectItem>
                            <SelectItem value="female">Female</SelectItem>
                            <SelectItem value="male">Male</SelectItem>
                          </SelectContent>
                        </Select>
                      )}
                    />
                  </Field>
                )}
              </div>
            </FieldSet>

            <FieldSet>
              <FieldLegend>Clinical inputs</FieldLegend>
              <FieldDescription>
                The inputs of the served clinical model, as the API lists them.
              </FieldDescription>
              <div className="grid gap-4 sm:grid-cols-2">
                {inputs.map((input) => {
                  const error = errors.features?.[input.name]
                  const id = `feature-${input.name}`
                  return (
                    <Field key={input.name} data-invalid={!!error || undefined}>
                      <FieldLabel htmlFor={id}>{humanize(input.name)}</FieldLabel>
                      {input.kind === "numeric" ? (
                        <Input
                          id={id}
                          inputMode="decimal"
                          placeholder="Unknown"
                          aria-invalid={!!error || undefined}
                          {...form.register(`features.${input.name}`)}
                        />
                      ) : (
                        <Controller
                          control={form.control}
                          name={`features.${input.name}`}
                          render={({ field }) => (
                            <Select value={field.value} onValueChange={field.onChange}>
                              <SelectTrigger
                                id={id}
                                className="w-full"
                                aria-invalid={!!error || undefined}
                                onBlur={field.onBlur}
                              >
                                <SelectValue />
                              </SelectTrigger>
                              <SelectContent>
                                <SelectItem value={UNKNOWN}>Unknown</SelectItem>
                                {input.categories.map((c) => (
                                  <SelectItem key={c} value={c}>
                                    {humanize(c)}
                                  </SelectItem>
                                ))}
                              </SelectContent>
                            </Select>
                          )}
                        />
                      )}
                      <FieldError errors={[error]} />
                    </Field>
                  )
                })}
              </div>
            </FieldSet>

            <FieldSet>
              <FieldLegend>Imaging</FieldLegend>
              <Controller
                control={form.control}
                name="ctJobId"
                render={({ field, fieldState }) => (
                  <CtJobSelect
                    patientCode={patientCode}
                    value={field.value}
                    onChange={field.onChange}
                    invalid={fieldState.invalid}
                  />
                )}
              />
            </FieldSet>
          </FieldGroup>
          {mutation.isError && (
            <QueryError
              error={mutation.error}
              title="The assessment was not saved"
              className="mt-6"
            />
          )}
        </CardContent>
        <CardFooter className="justify-end gap-2 border-t">
          <Button
            type="button"
            variant="ghost"
            onClick={() => {
              form.reset(defaultValues(inputs))
              mutation.reset()
            }}
          >
            Clear
          </Button>
          <Button type="submit" disabled={mutation.isPending}>
            {mutation.isPending ? (
              <LoaderCircle className="animate-spin" aria-hidden />
            ) : (
              <ClipboardPlus aria-hidden />
            )}
            {mutation.isPending ? "Assessing…" : "Assess risk"}
          </Button>
        </CardFooter>
      </Card>
    </form>
  )
}

// ------------------------------------------------------------------ the result

function AssessmentResult({ result }: { result: ClinicalAssessmentResponse }) {
  const a = result.assessment
  const fused = result.risk_basis === "fused_risk"
  return (
    <Card aria-live="polite">
      <CardHeader>
        <CardDescription>
          {a.patient_code} · {formatDateTime(a.created_at)}
        </CardDescription>
        <CardTitle className="text-lg">
          {fused ? "Fused clinical + CT risk" : "Clinical risk"}
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        <div className="space-y-2">
          <RiskBadge risk={a.risk} band={a.risk_band} size="lg" />
          {result.risk_band_note && (
            <p className="text-xs text-muted-foreground">{result.risk_band_note}</p>
          )}
        </div>
        <dl className="grid grid-cols-2 gap-4">
          <DataItem label="Clinical model">{formatPercent(a.clinical_risk)}</DataItem>
          <DataItem label={`PLCOm2012 (${result.plco_horizon_years}-year)`}>
            {formatPercent(a.plco_risk)}
          </DataItem>
          <DataItem label="CT score">{formatPercent(a.ct_score)}</DataItem>
          <DataItem label="Fused risk">{formatPercent(a.fused_risk)}</DataItem>
        </dl>
        {(result.plco_note || result.warnings.length > 0) && (
          <Alert>
            <FileWarning aria-hidden />
            <AlertTitle>Notes</AlertTitle>
            <AlertDescription>
              <ul className="list-disc space-y-1 pl-4">
                {result.plco_note && <li>{result.plco_note}</li>}
                {result.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            </AlertDescription>
          </Alert>
        )}
        {result.top_shap.length > 0 && (
          <section className="space-y-2">
            <h3 className="text-sm font-medium">What the clinical model weighed most</h3>
            <ShapChart values={result.top_shap} unit={result.shap_unit} />
            <ul className="space-y-1 text-xs text-muted-foreground">
              {result.top_shap.map((s) => (
                <li key={s.feature}>{s.text}</li>
              ))}
            </ul>
            {result.shap_note && (
              <p className="text-xs text-muted-foreground">{result.shap_note}</p>
            )}
          </section>
        )}
        {result.interpretation && (
          <p className="flex gap-2 text-xs text-muted-foreground">
            <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
            {result.interpretation}
          </p>
        )}
        <p className="text-xs text-muted-foreground">
          Model version {a.model_version}. PLCOm2012 source: {result.plco_source}
        </p>
      </CardContent>
      <CardFooter className="justify-between gap-2 border-t">
        <p className="text-xs text-muted-foreground">{result.disclaimer}</p>
        <Button asChild variant="outline" size="sm">
          <Link href={`/patients/${a.patient_id}`}>
            <UserRound aria-hidden /> Patient record
          </Link>
        </Button>
      </CardFooter>
    </Card>
  )
}

// ------------------------------------------------------------------ the page body

/** Reads `?patient=` and `?ct_job=`: render inside a Suspense boundary. */
export function AssessView() {
  const params = useSearchParams()
  const models = useQuery(modelsQuery())
  const [result, setResult] = useState<ClinicalAssessmentResponse | null>(null)

  if (models.isPending) {
    return (
      <div className="grid gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <CardSkeleton lines={8} />
        <CardSkeleton chart />
      </div>
    )
  }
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
  const prefill = { patientCode: params.get("patient"), ctJobId: params.get("ct_job") }
  return (
    <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
      <AssessmentForm model={clinical} prefill={prefill} onResult={setResult} />
      {result ? (
        <AssessmentResult result={result} />
      ) : (
        <EmptyState
          icon={ScanLine}
          title="The result appears here"
          description="Fill in the patient's details and press Assess risk. The assessment is saved to the patient's record."
        />
      )}
    </div>
  )
}
