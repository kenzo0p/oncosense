"use client"

import { ArrowLeft, Eye, EyeOff, LogIn, Mail, LockKeyhole } from "lucide-react"
import Link from "next/link"
import { useRouter } from "next/navigation"
import { useId, useState } from "react"

import { BrandMark, HospitalLogo, PRODUCT_NAME } from "@/components/brand"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { useSelectedHospital } from "@/hooks/use-selected-hospital"
import { checkSignIn, signIn } from "@/lib/auth"
import type { Hospital } from "@/lib/hospitals"

import { LoginFeedback, type FeedbackState } from "./login-feedback"

/**
 * Screen 2: one login template, branded by the hospital (its colour, logo and name).
 * Credentials are never logged; `signIn` (lib/auth.ts) sends them nowhere until the API
 * has an authentication endpoint.
 */
export function HospitalLogin({ hospital }: { hospital: Hospital }) {
  const router = useRouter()
  const [, select] = useSelectedHospital()
  const ids = { user: useId(), password: useId(), remember: useId() }
  const [userId, setUserId] = useState("")
  const [password, setPassword] = useState("")
  const [remember, setRemember] = useState(false)
  const [showPassword, setShowPassword] = useState(false)
  const [errors, setErrors] = useState<{ userId?: string; password?: string }>({})
  const [feedback, setFeedback] = useState<FeedbackState | null>(null)
  const [forgot, setForgot] = useState(false)

  async function submit() {
    const found = checkSignIn({ userId, password })
    setErrors(found)
    if (found.userId || found.password) return
    setFeedback("loading")
    const result = await signIn({ hospitalId: hospital.id, userId, password, remember })
    setFeedback(result.status)
    if (result.status === "success") {
      select(hospital.id)
      router.push("/")
    }
  }

  return (
    <div className="grid overflow-hidden rounded-2xl border bg-card shadow-card lg:grid-cols-2">
      {/* The hospital's panel: its colour and logo (no photograph is supplied). */}
      <div
        className="relative flex flex-col justify-between gap-10 p-8 text-white"
        style={{
          background: `radial-gradient(120% 90% at 0% 0%, rgb(255 255 255 / 0.14), transparent 55%), linear-gradient(150deg, ${hospital.accent}, #0a1d31)`,
        }}
      >
        <div className="flex items-center gap-3">
          <HospitalLogo
            initials={hospital.initials}
            accent="rgb(255 255 255 / 0.15)"
            className="size-12 text-base ring-1 ring-white/30"
          />
          <div>
            <p className="text-lg font-semibold">{hospital.name}</p>
            <p className="text-sm text-white/75">{hospital.location}</p>
          </div>
        </div>
        <div className="space-y-3">
          <p className="text-2xl leading-snug font-semibold">
            Lung cancer risk assessment platform
          </p>
          <p className="text-sm text-white/80">
            Research prototype: predicted probabilities from research models, not diagnoses.
          </p>
          {hospital.placeholder && (
            <p className="inline-block rounded-md bg-white/12 px-2 py-1 text-xs text-white/85">
              Example hospital entry: replace it in lib/hospitals.ts
            </p>
          )}
        </div>
        <div className="flex items-center gap-2 text-sm text-white/80">
          <BrandMark className="size-7 rounded-lg" /> Powered by {PRODUCT_NAME}
        </div>
      </div>

      <form
        noValidate
        className="space-y-5 p-6 sm:p-8"
        onSubmit={(e) => {
          e.preventDefault()
          void submit()
        }}
      >
        <div className="space-y-1">
          <h2 className="text-xl font-semibold tracking-tight">Sign in</h2>
          <p className="text-sm text-muted-foreground">to {hospital.name}</p>
        </div>

        <div className="space-y-1.5">
          <Label htmlFor={ids.user}>Email or user ID</Label>
          <div className="relative">
            <Mail
              className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
              aria-hidden
            />
            <Input
              id={ids.user}
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              autoComplete="username"
              aria-invalid={!!errors.userId}
              aria-describedby={errors.userId ? `${ids.user}-error` : undefined}
              className="h-10 pl-9"
            />
          </div>
          {errors.userId && (
            <p id={`${ids.user}-error`} className="text-xs text-destructive">
              {errors.userId}
            </p>
          )}
        </div>

        <div className="space-y-1.5">
          <Label htmlFor={ids.password}>Password</Label>
          <div className="relative">
            <LockKeyhole
              className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
              aria-hidden
            />
            <Input
              id={ids.password}
              type={showPassword ? "text" : "password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete="current-password"
              aria-invalid={!!errors.password}
              aria-describedby={errors.password ? `${ids.password}-error` : undefined}
              className="h-10 pr-10 pl-9"
            />
            <button
              type="button"
              onClick={() => setShowPassword((v) => !v)}
              aria-label={showPassword ? "Hide password" : "Show password"}
              aria-pressed={showPassword}
              className="absolute top-1/2 right-2 flex size-7 -translate-y-1/2 items-center justify-center rounded-md text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
            >
              {showPassword ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
            </button>
          </div>
          {errors.password && (
            <p id={`${ids.password}-error`} className="text-xs text-destructive">
              {errors.password}
            </p>
          )}
        </div>

        <div className="flex items-center justify-between gap-3 text-sm">
          <label htmlFor={ids.remember} className="flex items-center gap-2">
            <input
              id={ids.remember}
              type="checkbox"
              checked={remember}
              onChange={(e) => setRemember(e.target.checked)}
              className="size-4 rounded accent-[var(--teal-ink)]"
            />
            Remember me
          </label>
          <button
            type="button"
            onClick={() => setForgot((v) => !v)}
            aria-expanded={forgot}
            className="text-teal-ink underline-offset-4 hover:underline"
          >
            Forgot password?
          </button>
        </div>
        {forgot && (
          <p className="rounded-lg bg-muted p-3 text-xs text-muted-foreground">
            There are no accounts yet, so there is no password to reset. When sign-in exists, your
            hospital&apos;s administrator resets passwords.
          </p>
        )}

        {feedback && <LoginFeedback state={feedback} hospital={hospital.name} />}

        <Button type="submit" size="lg" className="w-full" disabled={feedback === "loading"}>
          <LogIn aria-hidden /> Sign in
        </Button>

        <div className="flex items-center justify-between text-sm">
          <Link
            href="/login"
            className="inline-flex items-center gap-1 text-muted-foreground underline-offset-4 hover:underline"
          >
            <ArrowLeft className="size-3.5" aria-hidden /> Change hospital
          </Link>
          <Link href="/" className="text-muted-foreground underline-offset-4 hover:underline">
            Go to the dashboard
          </Link>
        </div>
      </form>
    </div>
  )
}
