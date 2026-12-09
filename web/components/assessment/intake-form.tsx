"use client"

import { zodResolver } from "@hookform/resolvers/zod"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import {
  ArrowLeft,
  ArrowRight,
  Check,
  ClipboardPlus,
  Info,
  LoaderCircle,
  RotateCcw,
} from "lucide-react"
import Link from "next/link"
import { useRouter } from "next/navigation"
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import {
  Controller,
  useForm,
  useWatch,
  type FieldErrors,
  type FieldPath,
  type Resolver,
  type UseFormReturn,
} from "react-hook-form"
import { toast } from "sonner"

import { QueryError } from "@/components/states"
import { Alert, AlertDescription } from "@/components/ui/alert"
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
  FieldContent,
  FieldDescription,
  FieldError,
  FieldGroup,
  FieldLabel,
  FieldLegend,
  FieldSet,
  FieldTitle,
} from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import {
  api,
  type ClinicalAssessmentResponse,
  type ClinicalInput,
  type ClinicalModel,
} from "@/lib/api/endpoints"
import { keys, patientQuery, patientsQuery, recordKeys } from "@/lib/api/queries"
import { formatDateTime, formatPercent, humanize } from "@/lib/format"
import {
  AGE_MAX,
  AGE_MIN,
  CIGARETTES_PER_PACK,
  CODE_RULE,
  defaultIntake,
  EDUCATION_OPTIONS,
  FIELD_LABEL,
  fieldUse,
  intakeSchema,
  isEverSmoker,
  NO_CT,
  otherInputs,
  packYears,
  PATIENT_CODE,
  RACE_OPTIONS,
  SCHEMA_FIELDS,
  SEX_OPTIONS,
  SMOKING_OPTIONS,
  stepFields,
  stepsFor,
  toAssessmentRequest,
  UNKNOWN,
  YES_NO_OPTIONS,
  type IntakeValues,
  type Option,
  type SchemaField,
} from "@/lib/intake"
import { cn } from "@/lib/utils"

type Form = UseFormReturn<IntakeValues>
type Name = FieldPath<IntakeValues>

// ------------------------------------------------------------------ field helpers

/** Why a schema field may not reach the model (shown under the field). */
function noteFor(model: ClinicalModel, name: SchemaField): string | null {
  const use = fieldUse(name, model)
  if (use === "model") return null
  if (use === "reference") return "Used by PLCOm2012 only; the served model does not take it."
  if (name === "age" || name === "sex")
    return "Saved with the patient record; the served model does not take it."
  return "Not sent: the served model does not take it."
}

function TextField({
  form,
  name,
  label,
  unit,
  placeholder,
  hint,
  numeric = "decimal",
  list,
}: {
  form: Form
  name: Name
  label: string
  unit?: string
  placeholder?: string
  hint?: ReactNode
  numeric?: "decimal" | "numeric" | false
  /** Id of a `<datalist>` of suggestions. */
  list?: string
}) {
  const { error } = form.getFieldState(name, form.formState)
  const id = `field-${name.replace(".", "-")}`
  return (
    <Field data-invalid={!!error || undefined}>
      <FieldLabel htmlFor={id}>{label}</FieldLabel>
      <div className="relative">
        <Input
          id={id}
          inputMode={numeric || undefined}
          list={list}
          autoComplete="off"
          spellCheck={false}
          placeholder={placeholder}
          aria-invalid={!!error || undefined}
          aria-describedby={`${id}-help`}
          className={cn(unit && "pr-16")}
          {...form.register(name)}
        />
        {unit && (
          <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-sm text-muted-foreground">
            {unit}
          </span>
        )}
      </div>
      <div id={`${id}-help`}>
        {error ? (
          <FieldError errors={[error]} />
        ) : (
          hint && <FieldDescription>{hint}</FieldDescription>
        )}
      </div>
    </Field>
  )
}

function ChoiceField({
  form,
  name,
  legend,
  options,
  hint,
  className,
}: {
  form: Form
  name: Name
  legend: string
  options: readonly (Option & { description?: string })[]
  hint?: string | null
  className?: string
}) {
  return (
    <Controller
      control={form.control}
      name={name}
      render={({ field, fieldState }) => (
        <FieldSet data-invalid={fieldState.invalid || undefined}>
          <FieldLegend variant="label">{legend}</FieldLegend>
          <RadioGroup
            name={name}
            value={typeof field.value === "string" ? field.value : ""}
            onValueChange={field.onChange}
            aria-label={legend}
            aria-invalid={fieldState.invalid || undefined}
            className={cn("grid gap-2", className)}
          >
            {options.map((o, i) => {
              const id = `field-${name}-${o.value}`
              return (
                <FieldLabel key={o.value} htmlFor={id}>
                  <Field orientation="horizontal" data-invalid={fieldState.invalid || undefined}>
                    <RadioGroupItem
                      id={id}
                      value={o.value}
                      ref={i === 0 ? field.ref : undefined}
                      onBlur={field.onBlur}
                      aria-invalid={fieldState.invalid || undefined}
                    />
                    <FieldContent>
                      <FieldTitle>{o.label}</FieldTitle>
                      {o.description && <FieldDescription>{o.description}</FieldDescription>}
                    </FieldContent>
                  </Field>
                </FieldLabel>
              )
            })}
          </RadioGroup>
          {fieldState.error ? (
            <FieldError errors={[fieldState.error]} />
          ) : (
            hint && <FieldDescription>{hint}</FieldDescription>
          )}
        </FieldSet>
      )}
    />
  )
}

function SelectField({
  form,
  name,
  label,
  options,
  unknownLabel,
  hint,
}: {
  form: Form
  name: Name
  label: string
  options: readonly Option[]
  unknownLabel: string
  hint?: string | null
}) {
  const id = `field-${name.replace(".", "-")}`
  return (
    <Controller
      control={form.control}
      name={name}
      render={({ field, fieldState }) => (
        <Field data-invalid={fieldState.invalid || undefined}>
          <FieldLabel htmlFor={id}>{label}</FieldLabel>
          <Select
            value={typeof field.value === "string" ? field.value : UNKNOWN}
            onValueChange={field.onChange}
          >
            <SelectTrigger
              id={id}
              ref={field.ref}
              onBlur={field.onBlur}
              className="w-full"
              aria-invalid={fieldState.invalid || undefined}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={UNKNOWN}>{unknownLabel}</SelectItem>
              {options.map((o) => (
                <SelectItem key={o.value} value={o.value}>
                  {o.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {fieldState.error ? (
            <FieldError errors={[fieldState.error]} />
          ) : (
            hint && <FieldDescription>{hint}</FieldDescription>
          )}
        </Field>
      )}
    />
  )
}

// ------------------------------------------------------------------ CT result choice

function CtJobSelect({ form }: { form: Form }) {
  const patientCode = useWatch({ control: form.control, name: "patientCode" })
  const patients = useQuery(patientsQuery({ limit: 500 }))
  const code = patientCode.trim()
  const match = PATIENT_CODE.test(code)
    ? patients.data?.items.find((p) => p.code === code)
    : undefined
  const detail = useQuery({ ...patientQuery(match?.id ?? -1), enabled: match !== undefined })
  const done = (detail.data?.ct_jobs ?? []).filter((j) => j.status === "done")

  let hint = "An existing patient's finished CT analyses can be combined with this assessment."
  if (match && detail.isPending) hint = "Loading this patient's CT analyses…"
  else if (match && done.length === 0) hint = "This patient has no finished CT analysis yet."
  else if (match)
    hint = "The CT score is fused with the clinical risk when a fusion model is served."

  return (
    <Controller
      control={form.control}
      name="ctJobId"
      render={({ field, fieldState }) => {
        const options = [...done]
        if (field.value !== NO_CT && !options.some((j) => j.job_id === field.value)) {
          options.unshift({
            job_id: field.value,
            status: "done",
            progress: 1,
            created_at: "",
            stage: null,
            patient_ct_score: null,
          })
        }
        return (
          <Field data-invalid={fieldState.invalid || undefined}>
            <FieldLabel htmlFor="field-ctJobId">CT result (optional)</FieldLabel>
            <Select value={field.value} onValueChange={field.onChange}>
              <SelectTrigger
                id="field-ctJobId"
                ref={field.ref}
                className="w-full"
                aria-invalid={fieldState.invalid || undefined}
              >
                <SelectValue placeholder="No CT result" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={NO_CT}>No CT result</SelectItem>
                {options.map((j) => (
                  <SelectItem key={j.job_id} value={j.job_id}>
                    {j.created_at ? formatDateTime(j.created_at) : `Job ${j.job_id.slice(0, 8)}…`}
                    {j.patient_ct_score !== null &&
                      ` · CT score ${formatPercent(j.patient_ct_score)}`}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {fieldState.error ? (
              <FieldError errors={[fieldState.error]} />
            ) : (
              <FieldDescription>{hint}</FieldDescription>
            )}
          </Field>
        )
      }}
    />
  )
}

// ------------------------------------------------------------------ steps

function PatientCodeField({ form }: { form: Form }) {
  const patients = useQuery(patientsQuery({ limit: 500 }))
  const code = useWatch({ control: form.control, name: "patientCode" }).trim()
  const existing = patients.data?.items.find((p) => p.code === code)
  return (
    <>
      <TextField
        form={form}
        name="patientCode"
        label="Patient code"
        placeholder="e.g. P-0042"
        numeric={false}
        list="patient-codes"
        hint={
          existing
            ? `Existing patient: ${existing.n_assessments} earlier assessment${existing.n_assessments === 1 ? "" : "s"}.`
            : `A new code creates a patient. ${CODE_RULE}.`
        }
      />
      <datalist id="patient-codes">
        {patients.data?.items.map((p) => (
          <option key={p.id} value={p.code} />
        ))}
      </datalist>
    </>
  )
}

function Demographics({ form, model }: { form: Form; model: ClinicalModel }) {
  const askRace = fieldUse("race_ethnicity", model) !== null
  return (
    <FieldGroup>
      <PatientCodeField form={form} />
      <div className="grid gap-5 sm:grid-cols-2">
        <TextField
          form={form}
          name="age"
          label="Age"
          unit="years"
          numeric="numeric"
          hint={noteFor(model, "age") ?? `${AGE_MIN} to ${AGE_MAX} years.`}
        />
        <ChoiceField
          form={form}
          name="sex"
          legend="Sex"
          options={SEX_OPTIONS}
          className="grid-cols-2"
          hint={noteFor(model, "sex")}
        />
        <TextField
          form={form}
          name="bmi"
          label="BMI"
          unit="kg/m²"
          placeholder="Unknown"
          hint={noteFor(model, "bmi") ?? "Body-mass index. Leave blank if unknown."}
        />
        <SelectField
          form={form}
          name="education"
          label="Education"
          options={EDUCATION_OPTIONS}
          unknownLabel="Not recorded"
          hint={noteFor(model, "education") ?? "Highest level completed."}
        />
        {askRace && (
          <SelectField
            form={form}
            name="race_ethnicity"
            label="Race / ethnicity"
            options={RACE_OPTIONS}
            unknownLabel="Not recorded"
            hint={noteFor(model, "race_ethnicity") ?? "As self-reported."}
          />
        )}
      </div>
    </FieldGroup>
  )
}

function PackYears({ form }: { form: Form }) {
  const [status, cpd, years] = useWatch({
    control: form.control,
    name: ["smoking_status", "cigarettes_per_day", "smoking_duration"],
  })
  const value = packYears(status, cpd, years)
  return (
    <div
      className="flex items-center justify-between gap-4 rounded-lg border bg-muted/40 px-4 py-3"
      aria-live="polite"
    >
      <div>
        <p className="text-sm font-medium">Pack-years</p>
        <p className="text-xs text-muted-foreground">
          {status === "never"
            ? "Never smoked: 0 pack-years."
            : value === null
              ? "Enter cigarettes per day and years smoked."
              : `${cpd.trim()} cigarettes a day ÷ ${CIGARETTES_PER_PACK} per pack × ${years.trim()} years`}
        </p>
      </div>
      <p className="text-3xl font-semibold tabular-nums" data-testid="pack-years">
        {value === null ? "—" : value.toFixed(1)}
      </p>
    </div>
  )
}

function SmokingHistory({ form, model }: { form: Form; model: ClinicalModel }) {
  const status = useWatch({ control: form.control, name: "smoking_status" })
  return (
    <FieldGroup>
      <ChoiceField
        form={form}
        name="smoking_status"
        legend="Smoking status"
        className="sm:grid-cols-3"
        options={[
          { ...SMOKING_OPTIONS[0], description: "Not a smoker, now or before" },
          { ...SMOKING_OPTIONS[1], description: "Has quit smoking" },
          { ...SMOKING_OPTIONS[2], description: "Smokes now" },
        ]}
        hint={noteFor(model, "smoking_status")}
      />
      {isEverSmoker(status) && (
        <div className="grid gap-5 sm:grid-cols-2">
          <TextField
            form={form}
            name="cigarettes_per_day"
            label="Cigarettes per day"
            unit="a day"
            hint={noteFor(model, "cigarettes_per_day") ?? "On average, while smoking."}
          />
          <TextField
            form={form}
            name="smoking_duration"
            label="Years smoked"
            unit="years"
            hint={noteFor(model, "smoking_duration") ?? "Total years, leaving out years off."}
          />
          {status === "former" && (
            <TextField
              form={form}
              name="years_since_quitting"
              label="Years since quitting"
              unit="years"
              hint={noteFor(model, "years_since_quitting") ?? "0 if under a year ago."}
            />
          )}
        </div>
      )}
      <PackYears form={form} />
    </FieldGroup>
  )
}

function MedicalHistory({ form, model }: { form: Form; model: ClinicalModel }) {
  const flags: { name: SchemaField; legend: string }[] = [
    { name: "copd", legend: "COPD (chronic bronchitis or emphysema)" },
    { name: "personal_cancer_history", legend: FIELD_LABEL.personal_cancer_history },
    { name: "family_history_lung_cancer", legend: FIELD_LABEL.family_history_lung_cancer },
  ]
  return (
    <FieldGroup>
      {flags.map((f) => (
        <ChoiceField
          key={f.name}
          form={form}
          name={f.name}
          legend={f.legend}
          options={YES_NO_OPTIONS}
          className="grid-cols-3"
          hint={noteFor(model, f.name)}
        />
      ))}
      <FieldSet>
        <FieldLegend variant="label">Imaging</FieldLegend>
        <CtJobSelect form={form} />
      </FieldSet>
    </FieldGroup>
  )
}

function OtherInputs({ form, inputs }: { form: Form; inputs: readonly ClinicalInput[] }) {
  return (
    <FieldGroup>
      <FieldDescription>
        The served clinical model also takes these inputs, as the API lists them. Leave a value
        unknown if it is not recorded.
      </FieldDescription>
      <div className="grid gap-5 sm:grid-cols-2">
        {inputs.map((input) =>
          input.kind === "numeric" ? (
            <TextField
              key={input.name}
              form={form}
              name={`other.${input.name}`}
              label={humanize(input.name)}
              placeholder="Unknown"
            />
          ) : (
            <SelectField
              key={input.name}
              form={form}
              name={`other.${input.name}`}
              label={humanize(input.name)}
              options={input.categories.map((c) => ({ value: c, label: humanize(c) }))}
              unknownLabel="Unknown"
            />
          )
        )}
      </div>
    </FieldGroup>
  )
}

// ------------------------------------------------------------------ the form

function StepList({
  steps,
  current,
  onSelect,
}: {
  steps: { title: string; description: string }[]
  current: number
  onSelect: (index: number) => void
}) {
  return (
    <ol className="flex items-start">
      {steps.map((step, i) => {
        const done = i < current
        const active = i === current
        return (
          <li key={step.title} className="relative flex flex-1 flex-col items-center">
            {/* The line to the previous step: teal once that step is done. */}
            {i > 0 && (
              <span
                aria-hidden
                className={cn(
                  "absolute top-4 right-1/2 h-0.5 w-full -translate-y-1/2",
                  i <= current ? "bg-teal" : "bg-border"
                )}
              />
            )}
            <button
              type="button"
              disabled={i > current}
              onClick={() => onSelect(i)}
              aria-current={active ? "step" : undefined}
              className="group relative z-10 flex flex-col items-center gap-1.5 rounded-lg px-1 text-center outline-none focus-visible:ring-3 focus-visible:ring-ring/50 disabled:cursor-default"
            >
              <span
                className={cn(
                  "flex size-8 items-center justify-center rounded-full border-2 bg-card text-sm font-semibold transition-colors",
                  active && "border-teal bg-teal text-white shadow-[0_0_0_4px] shadow-teal/15",
                  done && "border-teal bg-teal/10 text-teal-ink",
                  !active && !done && "border-border text-muted-foreground"
                )}
                aria-hidden
              >
                {done ? <Check className="size-4" /> : i + 1}
              </span>
              <span className="min-w-0">
                <span
                  className={cn(
                    "block text-xs font-medium sm:text-sm",
                    active ? "text-foreground" : done ? "text-teal-ink" : "text-muted-foreground"
                  )}
                >
                  <span className="sr-only">
                    Step {i + 1}
                    {done ? ", done" : ""}:{" "}
                  </span>
                  {step.title}
                </span>
                <span className="hidden text-xs text-muted-foreground md:block">
                  {step.description}
                </span>
              </span>
            </button>
          </li>
        )
      })}
    </ol>
  )
}

export interface IntakeFormProps {
  model: ClinicalModel
  prefill?: { patientCode?: string | null; ctJobId?: string | null }
  /** Called with the saved assessment; by default the result page opens. */
  onSaved?: (result: ClinicalAssessmentResponse) => void
}

/**
 * The New assessment form in three steps (Demographics, Smoking history, Medical
 * history; a fourth for inputs only the served model takes). Each step is checked
 * before the next opens; the last one sends `POST /api/predict/clinical`.
 */
export function IntakeForm({ model, prefill = {}, onSaved }: IntakeFormProps) {
  const router = useRouter()
  const queryClient = useQueryClient()
  const others = useMemo(() => otherInputs(model), [model])
  const steps = useMemo(() => stepsFor(others), [others])
  const schema = useMemo(() => intakeSchema(others), [others])
  const form = useForm<IntakeValues>({
    resolver: zodResolver(schema) as Resolver<IntakeValues>,
    defaultValues: defaultIntake(others, prefill),
    mode: "onTouched",
  })
  // `moved`: the step was changed by the user, so its heading takes the focus (not on load).
  const [{ step, moved }, setPosition] = useState({ step: 0, moved: false })
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    if (moved) heading.current?.focus()
  }, [step, moved])

  const mutation = useMutation({
    mutationFn: (values: IntakeValues) => api.predictClinical(toAssessmentRequest(values, model)),
    onSuccess: (result) => {
      queryClient.setQueryData(keys.assessment(result.assessment.id), result)
      for (const key of recordKeys) void queryClient.invalidateQueries({ queryKey: key })
      toast.success(`Assessment saved for ${result.assessment.patient_code}`)
      if (onSaved) onSaved(result)
      else router.push(`/assessments/${result.assessment.id}`)
    },
  })

  const last = step === steps.length - 1
  const unused = SCHEMA_FIELDS.filter(
    (name) => fieldUse(name, model) === null && name !== "race_ethnicity"
  ).length

  function goTo(index: number) {
    setPosition({ step: index, moved: true })
  }

  async function next() {
    const names = stepFields(steps[step].id, others) as Name[]
    if (await form.trigger(names, { shouldFocus: true })) goTo(step + 1)
  }

  function onInvalid(errors: FieldErrors<IntakeValues>) {
    // An earlier step changed since it was checked: open the first step with an error.
    const failed = steps.findIndex((s) =>
      stepFields(s.id, others).some((name) => {
        const [head, tail] = name.split(".")
        const error = errors[head as keyof IntakeValues]
        return tail ? !!(error as Record<string, unknown> | undefined)?.[tail] : !!error
      })
    )
    if (failed >= 0 && failed !== step) goTo(failed)
  }

  return (
    <form
      noValidate
      onSubmit={(event) => {
        event.preventDefault()
        if (last) void form.handleSubmit((values) => mutation.mutate(values), onInvalid)(event)
        else void next()
      }}
    >
      <Card>
        <CardHeader className="gap-5">
          <StepList steps={steps} current={step} onSelect={goTo} />
          <div className="space-y-1 border-t pt-5">
            <CardTitle>
              <h2 ref={heading} tabIndex={-1} className="outline-none">
                {steps[step].title}
              </h2>
            </CardTitle>
            <CardDescription>
              Step {step + 1} of {steps.length}. Leave optional values blank or unknown if they are
              not recorded; the model handles missing values as it was trained to.
            </CardDescription>
          </div>
          {unused > 0 && steps[step].id !== "other" && (
            <Alert>
              <Info aria-hidden />
              <AlertDescription>
                The served clinical model ({model.model_type ?? model.run}) does not take{" "}
                {unused === SCHEMA_FIELDS.length - 1 ? "any" : `${unused}`} of these fields: they
                are checked here but marked &ldquo;not sent&rdquo;.{" "}
                <Link href="/about" className="underline underline-offset-4">
                  Served models
                </Link>
              </AlertDescription>
            </Alert>
          )}
        </CardHeader>
        <CardContent>
          {steps[step].id === "demographics" && <Demographics form={form} model={model} />}
          {steps[step].id === "smoking" && <SmokingHistory form={form} model={model} />}
          {steps[step].id === "medical" && <MedicalHistory form={form} model={model} />}
          {steps[step].id === "other" && <OtherInputs form={form} inputs={others} />}
          {mutation.isError && (
            <QueryError
              error={mutation.error}
              title="The assessment was not saved"
              className="mt-6"
            />
          )}
        </CardContent>
        <CardFooter className="justify-between gap-2 border-t">
          <Button
            type="button"
            variant="ghost"
            onClick={() => {
              form.reset(defaultIntake(others, prefill))
              mutation.reset()
              goTo(0)
            }}
          >
            <RotateCcw aria-hidden /> Start over
          </Button>
          <div className="flex gap-2">
            {step > 0 && (
              <Button type="button" variant="outline" onClick={() => goTo(step - 1)}>
                <ArrowLeft aria-hidden /> Back
              </Button>
            )}
            {last ? (
              <Button type="submit" disabled={mutation.isPending || mutation.isSuccess}>
                {mutation.isPending || mutation.isSuccess ? (
                  <LoaderCircle className="animate-spin" aria-hidden />
                ) : (
                  <ClipboardPlus aria-hidden />
                )}
                {mutation.isPending || mutation.isSuccess ? "Assessing…" : "Assess risk"}
              </Button>
            ) : (
              <Button type="submit">
                Next <ArrowRight aria-hidden />
              </Button>
            )}
          </div>
        </CardFooter>
      </Card>
    </form>
  )
}
