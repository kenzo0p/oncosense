import {
  ArrowDown,
  ArrowRight,
  Brain,
  ClipboardList,
  Combine,
  ScanLine,
  ShieldAlert,
  Sparkles,
} from "lucide-react"
import type { Metadata } from "next"

import { PageHeader } from "@/components/page-header"
import { PROTOTYPE_NOTICE } from "@/components/shell/banners"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { ServedModels } from "@/components/views/served-models"
import { cn } from "@/lib/utils"

export const metadata: Metadata = { title: "About" }

const STAGES = {
  clinical: {
    n: 1,
    icon: ClipboardList,
    title: "Clinical risk",
    text: "Tabular models from age, smoking history and medical history, compared with the published PLCOm2012 model.",
  },
  ct: {
    n: 2,
    icon: ScanLine,
    title: "CT imaging",
    text: "A 3D network scores nodule patches (patient score: the highest nodule), or a whole-scan model scores the scan.",
  },
  fusion: {
    n: 3,
    icon: Combine,
    title: "Fusion",
    text: "Clinical risk and CT score combined by a recalibrated model on the same patient-level split.",
  },
  explain: {
    n: 4,
    icon: Sparkles,
    title: "Explanations",
    text: "SHAP values for the clinical and fused risk, Grad-CAM heatmaps for CT.",
  },
} as const

function StageBox({ stage, className }: { stage: keyof typeof STAGES; className?: string }) {
  const s = STAGES[stage]
  return (
    <div className={cn("rounded-lg border bg-card p-3", className)}>
      <div className="flex items-center gap-2">
        <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-primary text-xs font-semibold text-primary-foreground">
          {s.n}
        </span>
        <s.icon className="size-4 text-muted-foreground" aria-hidden />
        <p className="text-sm font-medium">
          Stage {s.n}: {s.title}
        </p>
      </div>
      <p className="mt-1.5 text-xs text-muted-foreground">{s.text}</p>
    </div>
  )
}

function Arrow({ className }: { className?: string }) {
  return (
    <div
      className={cn("flex items-center justify-center text-muted-foreground", className)}
      aria-hidden
    >
      <ArrowDown className="size-4 md:hidden" />
      <ArrowRight className="hidden size-4 md:block" />
    </div>
  )
}

/** The four stages as a flow: clinical and CT feed fusion, which feeds the explanations. */
function PipelineDiagram() {
  return (
    <figure className="space-y-3">
      <div className="grid items-center gap-2 md:grid-cols-[minmax(0,1fr)_2rem_minmax(0,1fr)_2rem_minmax(0,1fr)]">
        <div className="space-y-2">
          <StageBox stage="clinical" />
          <StageBox stage="ct" />
        </div>
        <Arrow />
        <StageBox stage="fusion" />
        <Arrow />
        <StageBox stage="explain" />
      </div>
      <figcaption className="text-xs text-muted-foreground">
        Stages 1 and 2 each give a probability; Stage 3 combines them; Stage 4 explains the
        clinical, fused and CT predictions. Every stage is tested on the same held-out patients (one
        shared patient-level split).
      </figcaption>
    </figure>
  )
}

const DATASETS = [
  {
    name: "LUNA16",
    use: "CT scans with nodule annotations (Stage 2). Its candidate class is nodule or not, not malignancy; scans are mapped to their LIDC-IDRI patients before any split.",
    source: "Setio AAA, et al. Med Image Anal. 2017; luna16.grand-challenge.org",
  },
  {
    name: "LUNA25",
    use: "Low-dose CT scans from NLST with nodule malignancy labels and age and sex (Stages 1 to 3).",
    source: "Zenodo, doi:10.5281/zenodo.14673658 (table) and doi:10.5281/zenodo.14223624 (images)",
  },
  {
    name: "NLST",
    use: "The National Lung Screening Trial: clinical data and CT for Stage 1 and later work; reconciled with LUNA25, which comes from it.",
    source: "The Cancer Imaging Archive (TCIA) and the NCI Cancer Data Access System",
  },
]

const LIMITATIONS = [
  "A research prototype, not a medical device: not for screening, diagnosis or treatment.",
  "The models are trained on research datasets (screening-trial participants), not validated on any other population, and not externally validated.",
  "PLCOm2012 applies to people who have ever smoked; it gives no risk for never-smokers.",
  "LUNA25 has no smoking history, so its clinical model uses age and sex only.",
  "Risk bands are shown only when the configuration sets cut-offs with a cited source.",
  "SHAP values and Grad-CAM maps show what a model associated with a higher or lower predicted risk. They are not causes, lesion outlines or findings.",
  "Results from the synthetic demo or the synthetic cohort only show the software working; they mean nothing for any person.",
]

// Placeholders until the names are given: never fill these in with guesses.
const TEAM = ["Team member 1", "Team member 2", "Team member 3", "Team member 4"]
const GUIDE = "Project guide (name to be added)"

export default function AboutPage() {
  return (
    <>
      <PageHeader
        title="About"
        description="OncoSense: Advanced Predictive Modeling for Early Disease Prediction and Cancer Risk Assessment, the lung cancer module."
      />
      <div className="space-y-6">
        <Alert className="border-notice-border bg-notice text-notice-foreground">
          <ShieldAlert aria-hidden />
          <AlertTitle>{PROTOTYPE_NOTICE}</AlertTitle>
          <AlertDescription className="text-notice-foreground">
            This dashboard is a research prototype. It is not a medical device: do not use it to
            screen, diagnose or treat anyone. Its probabilities come from models trained on research
            datasets and are not validated for any patient population.
          </AlertDescription>
        </Alert>

        <Card>
          <CardHeader>
            <CardTitle>Aim</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-sm text-muted-foreground">
            <p>
              To study whether combining clinical risk factors with chest CT improves the prediction
              of lung cancer risk over either alone, and to show each prediction with an explanation
              of what the model associated with a higher or lower risk.
            </p>
            <p>
              Every model is evaluated on held-out patients with AUC (95% bootstrap CI), the Brier
              score and a calibration plot, and the clinical model is compared with the published
              PLCOm2012 model.
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Brain className="size-4" aria-hidden /> The pipeline
            </CardTitle>
            <CardDescription>Four stages, from inputs to explanations</CardDescription>
          </CardHeader>
          <CardContent>
            <PipelineDiagram />
          </CardContent>
        </Card>

        <div className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>Datasets</CardTitle>
              <CardDescription>
                Public research datasets; none is stored in the code
              </CardDescription>
            </CardHeader>
            <CardContent>
              <dl className="space-y-4 text-sm">
                {DATASETS.map((d) => (
                  <div key={d.name}>
                    <dt className="font-medium">{d.name}</dt>
                    <dd className="text-muted-foreground">{d.use}</dd>
                    <dd className="text-xs text-muted-foreground">Source: {d.source}</dd>
                  </div>
                ))}
              </dl>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Limitations</CardTitle>
            </CardHeader>
            <CardContent>
              <ul className="list-disc space-y-2 pl-5 text-sm text-muted-foreground">
                {LIMITATIONS.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
            </CardContent>
          </Card>
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>Team</CardTitle>
              <CardDescription>BE project</CardDescription>
            </CardHeader>
            <CardContent className="space-y-3 text-sm">
              <ul className="space-y-1">
                {TEAM.map((name) => (
                  <li key={name}>{name}</li>
                ))}
              </ul>
              <p>
                <span className="text-muted-foreground">Guide: </span>
                {GUIDE}
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Served models</CardTitle>
              <CardDescription>What the API behind this dashboard serves now</CardDescription>
            </CardHeader>
            <CardContent>
              <ServedModels />
            </CardContent>
          </Card>
        </div>

        <p className="text-xs text-muted-foreground">
          Patients are kept under pseudonymous codes only: never enter a name or another identifier.
        </p>
      </div>
    </>
  )
}
