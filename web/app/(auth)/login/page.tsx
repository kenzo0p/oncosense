import type { Metadata } from "next"

import { HospitalSelect } from "@/components/auth/hospital-select"

export const metadata: Metadata = { title: "Choose your hospital" }

export default function LoginPage() {
  return (
    <div className="mx-auto w-full max-w-3xl space-y-6">
      <div className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Choose your hospital</h1>
        <p className="text-sm text-muted-foreground">
          Sign-in uses your hospital&apos;s branding. Choosing one changes the branding only: this
          prototype does not separate data by hospital.
        </p>
      </div>
      <HospitalSelect />
    </div>
  )
}
