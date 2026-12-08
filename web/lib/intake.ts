/**
 * The New assessment intake (`/assessments/new`): three steps of the Stage 1 schema
 * fields (`lungrisk/clinical/features.py`, the predictors of PLCOm2012), their checks,
 * the live pack-years and the `POST /api/predict/clinical` request.
 *
 * Form values are kept as text while editing and named as the schema fields, so a
 * value goes to the API under its own name. Only the inputs the served clinical model
 * takes (and PLCOm2012's extra inputs) are sent: the API refuses any other feature.
 * Inputs of the served model that are not schema fields (the synthetic demo's made-up
 * markers) get a step of their own.
 */
import { z } from "zod"

import type {
  ClinicalAssessmentRequest,
  ClinicalInput,
  ClinicalModel,
  ShapValue,
} from "@/lib/api/endpoints"
import { humanize } from "@/lib/format"

/** As the API's `PATIENT_CODE` (api/schemas.py): a pseudonymous code, never a name. */
export const PATIENT_CODE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$/
export const CODE_RULE =
  "Use a pseudonymous code: 1 to 32 letters, digits, - or _ (no spaces, never a name)"
const JOB_ID = /^[0-9a-f]{32}$/
/** Select value for "not recorded" (Radix selects cannot hold an empty value). */
export const UNKNOWN = "__unknown__"
/** Select value for "no CT result". */
export const NO_CT = "__none__"

// The form's age range, from the dashboard's specification (40 to 90 years). An input
// check, not a clinical limit: the served run's own schema ranges (NLST: 55-74) are
// checked by the API, which answers 422 with the reason.
export const AGE_MIN = 40
export const AGE_MAX = 90

// One pack-year = an average of 20 cigarettes (1 pack) per day for 1 year, as
// lungrisk/clinical/transforms.py (CIGARETTES_PER_PACK).
// Source: US Preventive Services Task Force. Screening for Lung Cancer: US Preventive
// Services Task Force Recommendation Statement. JAMA. 2021;325(10):962-970.
// doi:10.1001/jama.2021.1117 (PMID 33687470)
export const CIGARETTES_PER_PACK = 20

// --------------------------------------------------------------------- schema fields

export const SCHEMA_FIELDS = [
  "age",
  "sex",
  "race_ethnicity",
  "education",
  "bmi",
  "smoking_status",
  "cigarettes_per_day",
  "smoking_duration",
  "years_since_quitting",
  "copd",
  "personal_cancer_history",
  "family_history_lung_cancer",
] as const
export type SchemaField = (typeof SCHEMA_FIELDS)[number]

export function isSchemaField(name: string): name is SchemaField {
  return (SCHEMA_FIELDS as readonly string[]).includes(name)
}

export interface Option {
  value: string
  label: string
}

/** The six education levels of the schema (`EDUCATION_LEVELS` in features.py). */
export const EDUCATION_OPTIONS: readonly Option[] = [
  { value: "1", label: "Less than high-school graduate" },
  { value: "2", label: "High-school graduate" },
  { value: "3", label: "Post-high-school training other than college" },
  { value: "4", label: "Some college" },
  { value: "5", label: "College graduate" },
  { value: "6", label: "Postgraduate or professional degree" },
]

/** The schema's race / ethnicity levels (`RACE_ETHNICITY_LEVELS` in features.py). */
export const RACE_OPTIONS: readonly Option[] = [
  { value: "white", label: "White" },
  { value: "black", label: "Black" },
  { value: "hispanic", label: "Hispanic" },
  { value: "asian", label: "Asian" },
  { value: "american_indian_alaska_native", label: "American Indian or Alaska Native" },
  { value: "native_hawaiian_pacific_islander", label: "Native Hawaiian or Pacific Islander" },
  { value: "other", label: "Other" },
]

export const SEX_OPTIONS: readonly Option[] = [
  { value: "female", label: "Female" },
  { value: "male", label: "Male" },
]

export const SMOKING_OPTIONS: readonly Option[] = [
  { value: "never", label: "Never smoked" },
  { value: "former", label: "Former smoker" },
  { value: "current", label: "Current smoker" },
]

export const YES_NO_OPTIONS: readonly Option[] = [
  { value: "yes", label: "Yes" },
  { value: "no", label: "No" },
  { value: "unknown", label: "Unknown" },
]

export const FIELD_LABEL: Record<SchemaField | "pack_years", string> = {
  age: "Age",
  sex: "Sex",
  race_ethnicity: "Race / ethnicity",
  education: "Education",
  bmi: "BMI",
  smoking_status: "Smoking status",
  cigarettes_per_day: "Cigarettes per day",
  smoking_duration: "Years smoked",
  years_since_quitting: "Years since quitting",
  copd: "COPD",
  personal_cancer_history: "Personal history of cancer",
  family_history_lung_cancer: "Lung cancer in a first-degree relative",
  pack_years: "Pack-years",
}

const UNIT: Partial<Record<string, string>> = {
  age: "years",
  bmi: "kg/m²",
  smoking_duration: "years",
  years_since_quitting: "years",
}

const FLAGS = new Set(["copd", "personal_cancer_history", "family_history_lung_cancer"])

// --------------------------------------------------------------------- form values

export type IntakeValues = Record<SchemaField, string> & {
  patientCode: string
  ctJobId: string
  /** Inputs of the served model that are not schema fields, by name. */
  other: Record<string, string>
}

export type IntakePath = keyof IntakeValues | `other.${string}`

export interface Step {
  id: "demographics" | "smoking" | "medical" | "other"
  title: string
  description: string
}

export const BASE_STEPS: readonly Step[] = [
  { id: "demographics", title: "Demographics", description: "Who the patient is" },
  { id: "smoking", title: "Smoking history", description: "Status and exposure" },
  { id: "medical", title: "Medical history", description: "Conditions and family" },
]
export const OTHER_STEP: Step = {
  id: "other",
  title: "Other model inputs",
  description: "Inputs only the served model takes",
}

/** The steps for a served model: the three schema steps, and one for its other inputs. */
export function stepsFor(others: readonly ClinicalInput[]): Step[] {
  return others.length > 0 ? [...BASE_STEPS, OTHER_STEP] : [...BASE_STEPS]
}

/** The fields a step checks before moving on. */
export function stepFields(step: Step["id"], others: readonly ClinicalInput[]): IntakePath[] {
  switch (step) {
    case "demographics":
      return ["patientCode", "age", "sex", "race_ethnicity", "education", "bmi"]
    case "smoking":
      return ["smoking_status", "cigarettes_per_day", "smoking_duration", "years_since_quitting"]
    case "medical":
      return ["copd", "personal_cancer_history", "family_history_lung_cancer", "ctJobId"]
    case "other":
      return others.map((input) => `other.${input.name}` as const)
  }
}

/** The served model's inputs the schema steps do not ask for. */
export function otherInputs(model: Pick<ClinicalModel, "inputs">): ClinicalInput[] {
  return model.inputs.filter((input) => !isSchemaField(input.name))
}

/** Whether a field is sent: as an input of the served model, as one of PLCOm2012's, or not. */
export function fieldUse(
  name: string,
  model: Pick<ClinicalModel, "inputs" | "reference_inputs">
): "model" | "reference" | null {
  if (model.inputs.some((input) => input.name === name)) return "model"
  if (model.reference_inputs.some((input) => input.name === name)) return "reference"
  return null
}

export function defaultIntake(
  others: readonly ClinicalInput[],
  prefill: { patientCode?: string | null; ctJobId?: string | null } = {}
): IntakeValues {
  return {
    patientCode: prefill.patientCode ?? "",
    age: "",
    sex: "",
    race_ethnicity: UNKNOWN,
    education: UNKNOWN,
    bmi: "",
    smoking_status: "",
    cigarettes_per_day: "",
    smoking_duration: "",
    years_since_quitting: "",
    copd: "",
    personal_cancer_history: "",
    family_history_lung_cancer: "",
    ctJobId: prefill.ctJobId && JOB_ID.test(prefill.ctJobId) ? prefill.ctJobId : NO_CT,
    other: Object.fromEntries(
      others.map((input) => [input.name, input.kind === "numeric" ? "" : UNKNOWN])
    ),
  }
}

// --------------------------------------------------------------------- checks

/** A finite number typed as text, or `null` for blank or not a number. */
export function parseNumber(text: string | undefined): number | null {
  const trimmed = (text ?? "").trim()
  if (trimmed === "") return null
  const n = Number(trimmed)
  return Number.isFinite(n) ? n : null
}

function isBlank(text: string | undefined): boolean {
  return (text ?? "").trim() === ""
}

export function isEverSmoker(status: string): boolean {
  return status === "former" || status === "current"
}

export interface Issue {
  path: IntakePath
  message: string
}

/**
 * Every problem with the form values, as `{path, message}`. Smoking amounts are only
 * checked for ever smokers, years since quitting only for former smokers (the fields
 * are hidden otherwise). The logical checks are the schema's (features.py): an ever
 * smoker smoked more than 0 cigarettes a day for more than 0 years, and years smoked
 * plus years since quitting is at most the age.
 */
export function checkIntake(values: IntakeValues, others: readonly ClinicalInput[]): Issue[] {
  const issues: Issue[] = []
  const add = (path: IntakePath, message: string) => issues.push({ path, message })

  const code = values.patientCode.trim()
  if (code === "") add("patientCode", "Enter the patient's code")
  else if (!PATIENT_CODE.test(code)) add("patientCode", CODE_RULE)

  const age = parseNumber(values.age)
  let validAge: number | null = null
  if (isBlank(values.age)) add("age", "Enter the age in years")
  else if (age === null || !Number.isInteger(age)) add("age", "Age is a whole number of years")
  else if (age < AGE_MIN || age > AGE_MAX)
    add("age", `Age must be from ${AGE_MIN} to ${AGE_MAX} years`)
  else validAge = age

  if (!SEX_OPTIONS.some((o) => o.value === values.sex)) add("sex", "Choose the sex")
  if (
    values.race_ethnicity !== UNKNOWN &&
    !RACE_OPTIONS.some((o) => o.value === values.race_ethnicity)
  )
    add("race_ethnicity", "Choose one of the listed values")
  if (values.education !== UNKNOWN && !EDUCATION_OPTIONS.some((o) => o.value === values.education))
    add("education", "Choose one of the listed levels")
  if (!isBlank(values.bmi)) {
    const bmi = parseNumber(values.bmi)
    if (bmi === null || bmi <= 0)
      add("bmi", "Enter BMI as a number above 0 (kg/m²), or leave it blank if unknown")
  }

  const status = values.smoking_status
  if (!SMOKING_OPTIONS.some((o) => o.value === status))
    add("smoking_status", "Choose the smoking status")
  if (isEverSmoker(status)) {
    const cpd = parseNumber(values.cigarettes_per_day)
    if (isBlank(values.cigarettes_per_day))
      add("cigarettes_per_day", "Enter the cigarettes smoked per day")
    else if (cpd === null || cpd <= 0)
      add("cigarettes_per_day", "Cigarettes per day must be a number above 0")

    const years = parseNumber(values.smoking_duration)
    let validYears: number | null = null
    if (isBlank(values.smoking_duration)) add("smoking_duration", "Enter the years smoked")
    else if (years === null || years <= 0)
      add("smoking_duration", "Years smoked must be a number above 0")
    else if (validAge !== null && years > validAge)
      add("smoking_duration", "Years smoked cannot be more than the age")
    else validYears = years

    if (status === "former") {
      const quit = parseNumber(values.years_since_quitting)
      if (isBlank(values.years_since_quitting))
        add("years_since_quitting", "Enter the years since quitting (0 if under a year)")
      else if (quit === null || quit < 0)
        add("years_since_quitting", "Years since quitting must be 0 or more")
      else if (validAge !== null && validYears !== null && validYears + quit > validAge)
        add(
          "years_since_quitting",
          "Years smoked plus years since quitting cannot be more than the age"
        )
    }
  }

  for (const name of ["copd", "personal_cancer_history", "family_history_lung_cancer"] as const) {
    if (!YES_NO_OPTIONS.some((o) => o.value === values[name]))
      add(name, "Choose yes, no or unknown")
  }

  if (values.ctJobId !== NO_CT && !JOB_ID.test(values.ctJobId))
    add("ctJobId", "Choose a finished CT analysis")

  for (const input of others) {
    const raw = values.other[input.name] ?? ""
    if (input.kind === "numeric") {
      if (!isBlank(raw) && parseNumber(raw) === null)
        add(`other.${input.name}`, "Enter a number, or leave it blank if unknown")
    } else if (raw !== UNKNOWN && !input.categories.includes(raw)) {
      add(`other.${input.name}`, "Choose one of the listed values")
    }
  }
  return issues
}

/** The form's zod schema: plain text fields, every check in `checkIntake`. */
export function intakeSchema(others: readonly ClinicalInput[]) {
  const text = z.string()
  return z
    .object({
      patientCode: text,
      ctJobId: text,
      other: z.record(z.string(), z.string()),
      ...(Object.fromEntries(SCHEMA_FIELDS.map((name) => [name, text])) as Record<
        SchemaField,
        typeof text
      >),
    })
    .superRefine((values, ctx) => {
      for (const issue of checkIntake(values, others)) {
        ctx.addIssue({ code: "custom", path: issue.path.split("."), message: issue.message })
      }
    })
}

// --------------------------------------------------------------------- derived values

/**
 * Pack-years from cigarettes per day and years smoked (as `pack_years` in
 * transforms.py): 0 for a never smoker, `null` while either value is missing or not
 * above 0.
 */
export function packYears(status: string, cigarettesPerDay: string, yearsSmoked: string) {
  if (status === "never") return 0
  const cpd = parseNumber(cigarettesPerDay)
  const years = parseNumber(yearsSmoked)
  if (cpd === null || years === null || cpd <= 0 || years <= 0) return null
  return (cpd / CIGARETTES_PER_PACK) * years
}

type FeatureValue = number | string | null

const YES_NO_CODE: Record<string, FeatureValue> = { yes: 1, no: 0, unknown: null }

/** The schema fields as the API takes them (codings of features.py). */
export function schemaFeatures(values: IntakeValues): Record<SchemaField, FeatureValue> {
  const status = values.smoking_status
  const ever = isEverSmoker(status)
  return {
    age: parseNumber(values.age),
    sex: values.sex || null,
    race_ethnicity: values.race_ethnicity === UNKNOWN ? null : values.race_ethnicity,
    education: values.education === UNKNOWN ? null : parseNumber(values.education),
    bmi: parseNumber(values.bmi),
    smoking_status: status || null,
    // A never smoker smoked 0 cigarettes for 0 years; a current smoker quit 0 years ago
    // (the schema's definition).
    cigarettes_per_day: ever ? parseNumber(values.cigarettes_per_day) : 0,
    smoking_duration: ever ? parseNumber(values.smoking_duration) : 0,
    years_since_quitting: status === "former" ? parseNumber(values.years_since_quitting) : 0,
    copd: YES_NO_CODE[values.copd] ?? null,
    personal_cancer_history: YES_NO_CODE[values.personal_cancer_history] ?? null,
    family_history_lung_cancer: YES_NO_CODE[values.family_history_lung_cancer] ?? null,
  }
}

/** The API request for valid form values: the served model's inputs, then PLCOm2012's. */
export function toAssessmentRequest(
  values: IntakeValues,
  model: Pick<ClinicalModel, "inputs" | "reference_inputs">
): ClinicalAssessmentRequest {
  const schema = schemaFeatures(values)
  const features: Record<string, FeatureValue> = {}
  for (const input of [...model.inputs, ...model.reference_inputs]) {
    if (input.name in features) continue
    if (isSchemaField(input.name)) {
      features[input.name] = schema[input.name]
    } else {
      const raw = (values.other[input.name] ?? "").trim()
      if (input.kind === "numeric") features[input.name] = parseNumber(raw)
      else features[input.name] = raw === "" || raw === UNKNOWN ? null : raw
    }
  }
  const sex = values.sex === "female" || values.sex === "male" ? values.sex : null
  return {
    patient: { code: values.patientCode.trim(), age: parseNumber(values.age), sex },
    features,
    ct_job_id: values.ctJobId === NO_CT ? null : values.ctJobId,
  }
}

// --------------------------------------------------------------------- display

/** A feature's name for people: the schema's label, else the name humanized. */
export function inputLabel(name: string): string {
  return name in FIELD_LABEL ? FIELD_LABEL[name as SchemaField] : humanize(name)
}

function optionLabel(options: readonly Option[], value: string): string | undefined {
  return options.find((o) => o.value === value)?.label
}

function formatNumber(n: number): string {
  return Number.isInteger(n) ? String(n) : String(Number(n.toFixed(2)))
}

/** A feature value for people: "Yes" for a flag of 1, the education level's name, units. */
export function formatInputValue(name: string, value: unknown): string {
  if (value === null || value === undefined || value === "") return "Unknown"
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return "Unknown"
    if (FLAGS.has(name)) return value === 1 ? "Yes" : value === 0 ? "No" : formatNumber(value)
    if (name === "education") {
      const label = optionLabel(EDUCATION_OPTIONS, String(value))
      return label ? `${label} (level ${value})` : formatNumber(value)
    }
    const unit = UNIT[name]
    return unit ? `${formatNumber(value)} ${unit}` : formatNumber(value)
  }
  const text = String(value)
  const label =
    optionLabel(SEX_OPTIONS, text) ??
    optionLabel(SMOKING_OPTIONS, text) ??
    optionLabel(RACE_OPTIONS, text)
  return label ?? humanize(text)
}

/** A SHAP value's feature and the patient's value, as "Years smoked = 30 years". */
export function shapLabel(shap: Pick<ShapValue, "feature" | "value">): string {
  const raw = shap.value.trim()
  const lower = raw.toLowerCase()
  let value: unknown = raw
  if (raw === "" || lower === "nan" || lower === "none" || lower === "null") value = null
  else if (Number.isFinite(Number(raw))) value = Number(raw)
  return `${inputLabel(shap.feature)} = ${formatInputValue(shap.feature, value)}`
}

/** The stored inputs grouped as the form's steps, schema fields in the form's order. */
export function groupInputs(
  features: Record<string, unknown>
): { title: string; items: { name: string; label: string; value: string }[] }[] {
  const groups: { title: string; names: string[] }[] = [
    { title: "Demographics", names: ["age", "sex", "race_ethnicity", "education", "bmi"] },
    {
      title: "Smoking history",
      names: ["smoking_status", "cigarettes_per_day", "smoking_duration", "years_since_quitting"],
    },
    { title: "Medical history", names: [...FLAGS] },
  ]
  const known = new Set(groups.flatMap((g) => g.names))
  groups.push({
    title: "Other model inputs",
    names: Object.keys(features).filter((n) => !known.has(n)),
  })
  return groups
    .map((group) => ({
      title: group.title,
      items: group.names
        .filter((name) => name in features)
        .map((name) => ({
          name,
          label: inputLabel(name),
          value: formatInputValue(name, features[name]),
        })),
    }))
    .filter((group) => group.items.length > 0)
}

/** Pack-years from stored inputs, when both amounts are there (as the API derives it). */
export function storedPackYears(features: Record<string, unknown>): number | null {
  const cpd = features.cigarettes_per_day
  const years = features.smoking_duration
  if (typeof cpd !== "number" || typeof years !== "number") return null
  if (!Number.isFinite(cpd) || !Number.isFinite(years) || cpd < 0 || years < 0) return null
  return (cpd / CIGARETTES_PER_PACK) * years
}
