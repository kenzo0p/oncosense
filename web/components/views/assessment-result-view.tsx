"use client"

import { useQuery } from "@tanstack/react-query"
import {
  BookOpen,
  ClipboardPlus,
  FileQuestion,
  FileWarning,
  Info,
  Printer,
  ScanLine,
  UserRound,
} from "lucide-react"
import Link from "next/link"

import { ShapChart } from "@/components/charts"
import { DataItem } from "@/components/metric"
import { PageHeader } from "@/components/page-header"
import { RiskComparison } from "@/components/assessment/risk-comparison"
import { RiskGauge } from "@/components/assessment/risk-gauge"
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
import { Skeleton } from "@/components/ui/skeleton"
import { isApiError } from "@/lib/api/client"
import type { ClinicalAssessmentResponse } from "@/lib/api/endpoints"
import { assessmentQuery } from "@/lib/api/queries"
import { formatDateTime, formatPercent, humanize } from "@/lib/format"
import { FIELD_LABEL, groupInputs, storedPackYears } from "@/lib/intake"

const SHAP_FALLBACK =
  "SHAP values are in log-odds, relative to the average over the model's reference patients. They describe the model, not biology."

/** Plain-language meanings of the terms on this page. */
const TERMS: [string, string][] = [
  [
    "Predicted risk",
    "The model's estimated probability of lung cancer for someone with these inputs. It is a research estimate, not a diagnosis: most people with a high predicted risk do not have cancer, and a low one does not rule it out.",
  ],
  [
    "Risk band",
    "A label (low, intermediate, high) given by cut-offs on the predicted risk. Bands are shown only when the configuration sets cut-offs with a cited source; the source is printed under the gauge.",
  ],
  [
    "PLCOm2012",
    "A published lung cancer risk model (Tammemägi et al., 2013) computed from the same inputs, shown for comparison. It applies only to people who have ever smoked.",
  ],
  [
    "Fused risk",
    "When a CT score is used, the clinical risk and the CT score are combined by the Stage 3 fusion model into one probability.",
  ],
  [
    "SHAP value",
    "How much one input moved this prediction up or down from the model's average, in log-odds (the logarithm of probability / (1 − probability)). It describes what the model associated with higher or lower predicted risk; it says nothing about biology.",
  ],
]

function TermsCard() {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <BookOpen className="size-4 text-teal-ink" aria-hidden /> Terms on this page
        </CardTitle>
        <CardDescription>What the numbers and labels mean, in plain language.</CardDescription>
      </CardHeader>
      <CardContent>
        <dl className="grid gap-x-8 gap-y-4 md:grid-cols-2">
          {TERMS.map(([term, meaning]) => (
            <div key={term} className="space-y-1">
              <dt className="text-sm font-medium">{term}</dt>
              <dd className="text-sm text-muted-foreground">{meaning}</dd>
            </div>
          ))}
        </dl>
      </CardContent>
    </Card>
  )
}

function GaugeCard({ result }: { result: ClinicalAssessmentResponse }) {
  const a = result.assessment
  const fused = result.risk_basis === "fused_risk"
  const label = fused ? "Fused clinical + CT risk" : "Clinical model risk"
  return (
    <Card>
      <CardHeader>
        <CardTitle>Predicted risk</CardTitle>
        <CardDescription>
          {fused
            ? "The clinical risk fused with the CT score by the Stage 3 model."
            : "The served clinical model's predicted probability."}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <RiskGauge
          key={a.id}
          risk={a.risk}
          cutoffs={result.risk_band_cutoffs}
          band={a.risk_band}
          label={label}
        />
        {result.risk_band_note && (
          <p className="text-xs text-muted-foreground">{result.risk_band_note}</p>
        )}
        {fused && (
          <dl className="grid grid-cols-3 gap-3 border-t pt-4">
            <DataItem label="Clinical">{formatPercent(a.clinical_risk)}</DataItem>
            <DataItem label="CT score">{formatPercent(a.ct_score)}</DataItem>
            <DataItem label="Fused">{formatPercent(a.fused_risk)}</DataItem>
          </dl>
        )}
      </CardContent>
      {result.risk_band_cutoffs && (
        <CardFooter className="border-t text-xs text-muted-foreground">
          Band cut-offs: {result.risk_band_cutoffs.source}
        </CardFooter>
      )}
    </Card>
  )
}

function ShapCard({ result }: { result: ClinicalAssessmentResponse }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>What the clinical model weighed most</CardTitle>
        <CardDescription>
          Inputs sorted by the size of their SHAP value for this patient. Red bars are associated
          with higher predicted risk, blue bars with lower predicted risk.
        </CardDescription>
      </CardHeader>
      <CardContent>
        {result.top_shap.length > 0 ? (
          <ShapChart values={result.top_shap} unit={result.shap_unit} />
        ) : (
          <p className="text-sm text-muted-foreground">
            {result.shap_note ?? "No SHAP values were returned for this assessment."}
          </p>
        )}
      </CardContent>
      <CardFooter className="gap-2 border-t text-xs text-muted-foreground">
        <Info className="size-3.5 shrink-0" aria-hidden />
        {result.interpretation ?? SHAP_FALLBACK}
      </CardFooter>
    </Card>
  )
}

function InputsCard({ result }: { result: ClinicalAssessmentResponse }) {
  const a = result.assessment
  const features = (a.inputs.features ?? {}) as Record<string, unknown>
  const groups = groupInputs(features)
  const pack = storedPackYears(features)
  const ctJob = typeof a.inputs.ct_job_id === "string" ? a.inputs.ct_job_id : null
  return (
    <Card>
      <CardHeader>
        <CardTitle>Inputs</CardTitle>
        <CardDescription>What was sent to the model for this assessment.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        {groups.length === 0 && (
          <p className="text-sm text-muted-foreground">No clinical inputs were stored.</p>
        )}
        {groups.map((group) => (
          <section key={group.title} className="space-y-2">
            <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
              {group.title}
            </h3>
            <dl className="divide-y rounded-lg border text-sm">
              {group.items.map((item) => (
                <div key={item.name} className="flex justify-between gap-4 px-3 py-2">
                  <dt className="text-muted-foreground">{item.label}</dt>
                  <dd className="text-right font-medium">{item.value}</dd>
                </div>
              ))}
              {group.title === "Smoking history" && pack !== null && (
                <div className="flex justify-between gap-4 px-3 py-2">
                  <dt className="text-muted-foreground">{FIELD_LABEL.pack_years} (derived)</dt>
                  <dd className="text-right font-medium tabular-nums">{pack.toFixed(1)}</dd>
                </div>
              )}
            </dl>
          </section>
        ))}
        <section className="space-y-2">
          <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
            Models
          </h3>
          <dl className="divide-y rounded-lg border text-sm">
            {Object.entries(result.runs).map(([stage, run]) => (
              <div key={stage} className="flex justify-between gap-4 px-3 py-2">
                <dt className="text-muted-foreground">{humanize(stage)}</dt>
                <dd className="truncate text-right font-mono text-xs leading-5">{run}</dd>
              </div>
            ))}
            <div className="flex justify-between gap-4 px-3 py-2">
              <dt className="text-muted-foreground">CT analysis</dt>
              <dd className="text-right">
                {ctJob ? (
                  <Link href={`/ct/${ctJob}`} className="underline underline-offset-4">
                    {ctJob.slice(0, 8)}…
                  </Link>
                ) : (
                  "None"
                )}
              </dd>
            </div>
          </dl>
        </section>
      </CardContent>
    </Card>
  )
}

function ResultSkeleton() {
  return (
    <div className="space-y-6" aria-busy="true" aria-label="Loading the assessment">
      <div className="space-y-2">
        <Skeleton className="h-7 w-64" />
        <Skeleton className="h-4 w-96 max-w-full" />
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <CardSkeleton chart />
        <CardSkeleton lines={5} />
      </div>
      <CardSkeleton chart />
    </div>
  )
}

/** `/assessments/[id]`: one saved assessment, as the API answered it. */
export function AssessmentResultView({ id }: { id: number }) {
  const query = useQuery(assessmentQuery(id))

  if (query.isPending) return <ResultSkeleton />
  if (query.isError) {
    if (isApiError(query.error) && query.error.status === 404) {
      return (
        <EmptyState
          icon={FileQuestion}
          title={`No assessment #${id}`}
          description="It may have been made against another database. Start a new assessment, or find the patient in the list."
          action={{ label: "New assessment", href: "/assessments/new", icon: ClipboardPlus }}
        />
      )
    }
    return (
      <QueryError
        error={query.error}
        title="Could not load this assessment"
        onRetry={() => query.refetch()}
      />
    )
  }

  const result = query.data
  const a = result.assessment
  const code = encodeURIComponent(a.patient_code)
  return (
    <div className="space-y-6">
      <PageHeader
        title={`Assessment #${a.id}`}
        description={
          <>
            Patient{" "}
            <Link
              href={`/patients/${a.patient_id}`}
              className="font-medium text-foreground underline-offset-4 hover:underline"
            >
              {a.patient_code}
            </Link>{" "}
            · {formatDateTime(a.created_at)}
          </>
        }
        actions={
          <>
            <Button variant="outline" onClick={() => window.print()}>
              <Printer aria-hidden /> Print or save as PDF
            </Button>
            <Button asChild variant="outline">
              <Link href={`/patients/${a.patient_id}`}>
                <UserRound aria-hidden /> Patient record
              </Link>
            </Button>
            <Button asChild variant="outline">
              <Link href={`/assessments/new?patient=${code}`}>
                <ClipboardPlus aria-hidden /> Assess again
              </Link>
            </Button>
            <Button asChild>
              <Link href={`/ct?patient=${code}`}>
                <ScanLine aria-hidden /> Add CT scan
              </Link>
            </Button>
          </>
        }
      />

      <Alert>
        <Info aria-hidden />
        <AlertTitle>A prediction is not a diagnosis</AlertTitle>
        <AlertDescription>
          These are probabilities from research models. They cannot confirm or rule out lung cancer,
          and must not be used to screen, diagnose or treat anyone.
        </AlertDescription>
      </Alert>

      {result.warnings.length > 0 && (
        <Alert>
          <FileWarning aria-hidden />
          <AlertTitle>Notes from the API</AlertTitle>
          <AlertDescription>
            <ul className="list-disc space-y-1 pl-4">
              {result.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          </AlertDescription>
        </Alert>
      )}

      <div className="grid items-start gap-6 lg:grid-cols-2">
        <GaugeCard result={result} />
        <RiskComparison
          clinical={a.clinical_risk}
          plco={a.plco_risk}
          plcoNote={result.plco_note}
          horizonYears={result.plco_horizon_years}
          fused={result.risk_basis === "fused_risk"}
        />
      </div>

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <ShapCard result={result} />
        <InputsCard result={result} />
      </div>

      <TermsCard />

      <p className="text-xs text-muted-foreground">
        {result.disclaimer} PLCOm2012 source: {result.plco_source}
      </p>
    </div>
  )
}
