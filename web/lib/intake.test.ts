import { describe, expect, it } from "vitest"

import type { ClinicalInput, ClinicalModel } from "@/lib/api/endpoints"

import {
  checkIntake,
  defaultIntake,
  fieldUse,
  formatInputValue,
  groupInputs,
  intakeSchema,
  NO_CT,
  otherInputs,
  packYears,
  shapLabel,
  stepFields,
  stepsFor,
  storedPackYears,
  toAssessmentRequest,
  UNKNOWN,
  type IntakeValues,
} from "./intake"

const num = (name: string): ClinicalInput => ({ name, kind: "numeric", categories: [] })
const cat = (name: string, categories: string[]): ClinicalInput => ({
  name,
  kind: "categorical",
  categories,
})

/** A served model on the schema fields, with race / ethnicity only for PLCOm2012. */
const MODEL: Pick<ClinicalModel, "inputs" | "reference_inputs"> = {
  inputs: [
    num("age"),
    num("education"),
    num("bmi"),
    num("copd"),
    num("personal_cancer_history"),
    num("family_history_lung_cancer"),
    num("cigarettes_per_day"),
    num("smoking_duration"),
    num("years_since_quitting"),
    cat("sex", ["female", "male"]),
    cat("smoking_status", ["current", "former"]),
  ],
  reference_inputs: [cat("race_ethnicity", ["white", "black"])],
}

function valid(values: Partial<IntakeValues> = {}): IntakeValues {
  return {
    ...defaultIntake([]),
    patientCode: "PT-001",
    age: "62",
    sex: "female",
    bmi: "27.5",
    education: "4",
    smoking_status: "former",
    cigarettes_per_day: "20",
    smoking_duration: "30",
    years_since_quitting: "5",
    copd: "yes",
    personal_cancer_history: "no",
    family_history_lung_cancer: "unknown",
    ...values,
  }
}

function messages(values: IntakeValues, others: ClinicalInput[] = []) {
  return Object.fromEntries(checkIntake(values, others).map((i) => [i.path, i.message]))
}

describe("checkIntake", () => {
  it("accepts a complete form", () => {
    expect(checkIntake(valid(), [])).toEqual([])
  })

  it("asks for every required field of an empty form", () => {
    const m = messages(defaultIntake([]))
    expect(Object.keys(m).sort()).toEqual(
      [
        "patientCode",
        "age",
        "sex",
        "smoking_status",
        "copd",
        "personal_cancer_history",
        "family_history_lung_cancer",
      ].sort()
    )
    expect(m.age).toBe("Enter the age in years")
  })

  it.each([
    ["39", "Age must be from 40 to 90 years"],
    ["91", "Age must be from 40 to 90 years"],
    ["62.5", "Age is a whole number of years"],
    ["sixty", "Age is a whole number of years"],
    ["NaN", "Age is a whole number of years"],
  ])("refuses an age of %s", (age, message) => {
    expect(messages(valid({ age })).age).toBe(message)
  })

  it.each(["40", "90", " 65 "])("accepts an age of %s (the range includes its ends)", (age) => {
    expect(messages(valid({ age })).age).toBeUndefined()
  })

  it("checks patient codes as the API does", () => {
    expect(messages(valid({ patientCode: "Jane Doe" })).patientCode).toMatch(/pseudonymous/)
    expect(messages(valid({ patientCode: "  " })).patientCode).toBe("Enter the patient's code")
    expect(messages(valid({ patientCode: "a".repeat(33) })).patientCode).toMatch(/1 to 32/)
  })

  it("lets BMI be blank but not zero, negative or text", () => {
    expect(messages(valid({ bmi: "" })).bmi).toBeUndefined()
    for (const bmi of ["0", "-3", "abc"]) expect(messages(valid({ bmi })).bmi).toMatch(/above 0/)
  })

  it("needs the smoking amounts of ever smokers only", () => {
    const blank = { cigarettes_per_day: "", smoking_duration: "", years_since_quitting: "" }
    const former = messages(valid({ smoking_status: "former", ...blank }))
    expect(former.cigarettes_per_day).toBe("Enter the cigarettes smoked per day")
    expect(former.smoking_duration).toBe("Enter the years smoked")
    expect(former.years_since_quitting).toMatch(/Enter the years since quitting/)
    const current = messages(valid({ smoking_status: "current", ...blank }))
    expect(current.years_since_quitting).toBeUndefined() // hidden for current smokers
    expect(current.cigarettes_per_day).toBeDefined()
    expect(messages(valid({ smoking_status: "never", ...blank }))).toEqual({})
  })

  it("applies the schema's logic checks to smoking history", () => {
    expect(messages(valid({ cigarettes_per_day: "0" })).cigarettes_per_day).toMatch(/above 0/)
    expect(messages(valid({ smoking_duration: "0" })).smoking_duration).toMatch(/above 0/)
    expect(messages(valid({ age: "50", smoking_duration: "51" })).smoking_duration).toBe(
      "Years smoked cannot be more than the age"
    )
    expect(
      messages(valid({ age: "50", smoking_duration: "40", years_since_quitting: "11" }))
        .years_since_quitting
    ).toMatch(/plus years since quitting/)
    expect(messages(valid({ years_since_quitting: "0" })).years_since_quitting).toBeUndefined()
    expect(messages(valid({ years_since_quitting: "-1" })).years_since_quitting).toMatch(
      /0 or more/
    )
  })

  it("checks select values and the CT job id", () => {
    const m = messages(valid({ education: "9", race_ethnicity: "martian", ctJobId: "x" }))
    expect(Object.keys(m).sort()).toEqual(["ctJobId", "education", "race_ethnicity"])
    expect(messages(valid({ ctJobId: "a".repeat(32) }))).toEqual({})
  })

  it("checks the served model's other inputs", () => {
    const others = [num("marker"), cat("group", ["g1"])]
    const ok = valid({ other: { marker: "", group: UNKNOWN } })
    expect(checkIntake(ok, others)).toEqual([])
    const bad = messages(valid({ other: { marker: "x", group: "g9" } }), others)
    expect(bad["other.marker"]).toMatch(/number/)
    expect(bad["other.group"]).toMatch(/listed/)
  })

  it("does not change the values it checks", () => {
    const values = valid({ age: "39" })
    const copy = structuredClone(values)
    checkIntake(values, [])
    expect(values).toEqual(copy)
  })
})

describe("intakeSchema", () => {
  it("reports each problem at its field", () => {
    const result = intakeSchema([]).safeParse(valid({ age: "95", sex: "" }))
    expect(result.success).toBe(false)
    const paths = result.error?.issues.map((i) => i.path.join("."))
    expect(paths).toEqual(["age", "sex"])
  })

  it("puts other inputs' problems under other.<name>", () => {
    const result = intakeSchema([num("m")]).safeParse(valid({ other: { m: "x" } }))
    expect(result.error?.issues[0].path).toEqual(["other", "m"])
  })
})

describe("packYears", () => {
  it.each([
    ["former", "20", "30", 30],
    ["current", "10", "15", 7.5],
    ["current", " 40 ", "1", 2],
    ["never", "", "", 0],
    ["never", "20", "30", 0],
    ["former", "", "30", null],
    ["former", "20", "", null],
    ["former", "0", "30", null],
    ["former", "abc", "30", null],
    ["", "20", "30", 30],
  ])("%s, %s a day for %s years: %s", (status, cpd, years, expected) => {
    expect(packYears(status, cpd, years)).toBe(expected)
  })
})

describe("toAssessmentRequest", () => {
  it("sends the served model's inputs and PLCOm2012's, coded as the schema", () => {
    const request = toAssessmentRequest(valid({ race_ethnicity: "white" }), MODEL)
    expect(request).toEqual({
      patient: { code: "PT-001", age: 62, sex: "female" },
      features: {
        age: 62,
        education: 4,
        bmi: 27.5,
        copd: 1,
        personal_cancer_history: 0,
        family_history_lung_cancer: null,
        cigarettes_per_day: 20,
        smoking_duration: 30,
        years_since_quitting: 5,
        sex: "female",
        smoking_status: "former",
        race_ethnicity: "white",
      },
      ct_job_id: null,
    })
  })

  it("sends 0 smoking for never smokers and 0 years since quitting for current ones", () => {
    const never = toAssessmentRequest(valid({ smoking_status: "never" }), MODEL).features
    expect([never.cigarettes_per_day, never.smoking_duration, never.years_since_quitting]).toEqual([
      0, 0, 0,
    ])
    const current = toAssessmentRequest(valid({ smoking_status: "current" }), MODEL).features
    expect(current.years_since_quitting).toBe(0)
    expect(current.cigarettes_per_day).toBe(20)
  })

  it("sends unknowns as null and leaves out fields the model does not take", () => {
    const model = {
      inputs: [num("bmi"), num("marker"), cat("group", ["g1"])],
      reference_inputs: [],
    }
    const values = valid({
      bmi: "",
      education: UNKNOWN,
      other: { marker: " 1.5 ", group: UNKNOWN },
    })
    const request = toAssessmentRequest(values, model)
    expect(request.features).toEqual({ bmi: null, marker: 1.5, group: null })
    expect(request.patient).toEqual({ code: "PT-001", age: 62, sex: "female" })
  })

  it("sends the chosen CT job", () => {
    const id = "f".repeat(32)
    expect(toAssessmentRequest(valid({ ctJobId: id }), MODEL).ct_job_id).toBe(id)
    expect(toAssessmentRequest(valid({ ctJobId: NO_CT }), MODEL).ct_job_id).toBeNull()
  })

  it("does not change the form values", () => {
    const values = valid()
    const copy = structuredClone(values)
    toAssessmentRequest(values, MODEL)
    expect(values).toEqual(copy)
  })
})

describe("steps and fields", () => {
  it("adds a step for inputs that are not schema fields", () => {
    expect(stepsFor([]).map((s) => s.id)).toEqual(["demographics", "smoking", "medical"])
    const others = otherInputs({ inputs: [num("age"), num("demo_marker_a")] })
    expect(others.map((i) => i.name)).toEqual(["demo_marker_a"])
    expect(stepsFor(others).map((s) => s.id)).toContain("other")
    expect(stepFields("other", others)).toEqual(["other.demo_marker_a"])
  })

  it("says which model takes a field", () => {
    expect(fieldUse("age", MODEL)).toBe("model")
    expect(fieldUse("race_ethnicity", MODEL)).toBe("reference")
    expect(fieldUse("anything", MODEL)).toBeNull()
  })

  it("prefills a code and a well-formed CT job only", () => {
    expect(defaultIntake([], { patientCode: "P1", ctJobId: "a".repeat(32) })).toMatchObject({
      patientCode: "P1",
      ctJobId: "a".repeat(32),
    })
    expect(defaultIntake([], { ctJobId: "../x" }).ctJobId).toBe(NO_CT)
  })
})

describe("display", () => {
  it.each([
    ["copd", 1, "Yes"],
    ["copd", 0, "No"],
    ["education", 4, "Some college (level 4)"],
    ["age", 64, "64 years"],
    ["bmi", 27.456, "27.46 kg/m²"],
    ["sex", "female", "Female"],
    ["smoking_status", "former", "Former smoker"],
    ["race_ethnicity", "american_indian_alaska_native", "American Indian or Alaska Native"],
    ["demo_group", "group_2", "Group 2"],
    ["bmi", null, "Unknown"],
    ["bmi", Number.NaN, "Unknown"],
  ])("%s = %s reads %s", (name, value, text) => {
    expect(formatInputValue(name, value)).toBe(text)
  })

  it("labels SHAP values with the input and the patient's value", () => {
    expect(shapLabel({ feature: "smoking_duration", value: "30.0" })).toBe(
      "Years smoked = 30 years"
    )
    expect(shapLabel({ feature: "copd", value: "1.0" })).toBe("COPD = Yes")
    expect(shapLabel({ feature: "smoking_status", value: "current" })).toBe(
      "Smoking status = Current smoker"
    )
    expect(shapLabel({ feature: "bmi", value: "nan" })).toBe("BMI = Unknown")
    expect(shapLabel({ feature: "pack_years", value: "30.0" })).toBe("Pack-years = 30")
  })

  it("groups stored inputs as the form's steps", () => {
    const groups = groupInputs({ smoking_status: "former", age: 62, copd: 0, demo_marker_a: 1.2 })
    expect(groups.map((g) => g.title)).toEqual([
      "Demographics",
      "Smoking history",
      "Medical history",
      "Other model inputs",
    ])
    expect(groups[0].items).toEqual([{ name: "age", label: "Age", value: "62 years" }])
    expect(groupInputs({})).toEqual([])
  })

  it("derives pack-years from stored amounts only when both are numbers", () => {
    expect(storedPackYears({ cigarettes_per_day: 20, smoking_duration: 30 })).toBe(30)
    expect(storedPackYears({ cigarettes_per_day: null, smoking_duration: 30 })).toBeNull()
    expect(storedPackYears({})).toBeNull()
  })
})
