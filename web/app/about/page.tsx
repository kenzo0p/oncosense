import { ShieldAlert } from "lucide-react"
import type { Metadata } from "next"

import { PageHeader } from "@/components/page-header"
import { PROTOTYPE_NOTICE } from "@/components/shell/banners"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { ServedModels } from "@/components/views/served-models"

export const metadata: Metadata = { title: "About" }

const STAGES = [
  {
    title: "Stage 1: clinical risk",
    text: "A tabular model of lung cancer risk from clinical details (age, smoking history and so on), compared with the published PLCOm2012 model where its inputs are available.",
  },
  {
    title: "Stage 2: CT imaging",
    text: "A 3D network scores nodule patches of a chest CT (the patient score is the highest nodule probability), or a whole-scan model scores the scan.",
  },
  {
    title: "Stage 3: fusion",
    text: "Clinical risk and CT score combined by a recalibrated model, trained on the same patient-level split as the other stages.",
  },
  {
    title: "Stage 4: explanations",
    text: "SHAP values for the clinical and fused risk; Grad-CAM maps for CT. They show what the model associated with a higher or lower predicted risk, never a cause.",
  },
]

export default function AboutPage() {
  return (
    <>
      <PageHeader
        title="About"
        description="Advanced Predictive Modeling for Early Disease Prediction and Cancer Risk Assessment: the lung cancer module."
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

        <div className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle>The pipeline</CardTitle>
              <CardDescription>
                Four stages, each evaluated on the same held-out test patients
              </CardDescription>
            </CardHeader>
            <CardContent>
              <ol className="space-y-4">
                {STAGES.map((s, i) => (
                  <li key={s.title} className="flex gap-3">
                    <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-accent text-xs font-semibold text-accent-foreground">
                      {i + 1}
                    </span>
                    <div>
                      <p className="text-sm font-medium">{s.title}</p>
                      <p className="text-sm text-muted-foreground">{s.text}</p>
                    </div>
                  </li>
                ))}
              </ol>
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

        <Card>
          <CardHeader>
            <CardTitle>Reading the results</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-4 text-sm text-muted-foreground md:grid-cols-3">
            <p>
              <span className="font-medium text-foreground">Probabilities.</span> Every risk is a
              model probability for the outcome and horizon the model was trained on. It is not a
              diagnosis.
            </p>
            <p>
              <span className="font-medium text-foreground">Risk bands.</span> Low, intermediate and
              high are shown only when the API serves cut-offs with a cited source. Otherwise an
              assessment shows its probability with no band. Bands are always labelled; colour is
              never the only signal.
            </p>
            <p>
              <span className="font-medium text-foreground">Explanations.</span> SHAP values and
              Grad-CAM maps show what the model associated with a higher or lower predicted risk.
              They do not show causes.
            </p>
          </CardContent>
        </Card>

        <p className="text-xs text-muted-foreground">
          Patients are kept under pseudonymous codes only: never enter a name or another identifier.
        </p>
      </div>
    </>
  )
}
