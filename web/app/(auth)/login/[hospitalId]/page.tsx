import type { Metadata } from "next"
import { notFound } from "next/navigation"
import { Suspense } from "react"

import { HospitalLogin } from "@/components/auth/hospital-login"
import { Skeleton } from "@/components/ui/skeleton"
import { findHospital, HOSPITALS } from "@/lib/hospitals"

export const metadata: Metadata = { title: "Sign in" }

export function generateStaticParams() {
  return HOSPITALS.map((h) => ({ hospitalId: h.id }))
}

async function Login({ params }: { params: PageProps<"/login/[hospitalId]">["params"] }) {
  const { hospitalId } = await params
  const hospital = findHospital(hospitalId)
  if (!hospital) notFound()
  return <HospitalLogin hospital={hospital} />
}

export default function HospitalLoginPage({ params }: PageProps<"/login/[hospitalId]">) {
  return (
    <Suspense fallback={<Skeleton className="h-[32rem] rounded-2xl" />}>
      <Login params={params} />
    </Suspense>
  )
}
