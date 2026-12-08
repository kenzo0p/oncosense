import type { Metadata } from "next"
import { Suspense } from "react"

import { CardSkeleton } from "@/components/states"
import { PatientDetailView } from "@/components/views/patient-detail-view"

export const metadata: Metadata = { title: "Patient" }

async function PatientDetail({ params }: { params: PageProps<"/patients/[id]">["params"] }) {
  const { id } = await params
  return <PatientDetailView id={Number(id)} />
}

export default function PatientPage({ params }: PageProps<"/patients/[id]">) {
  return (
    <Suspense fallback={<CardSkeleton lines={4} />}>
      <PatientDetail params={params} />
    </Suspense>
  )
}
