import {
  CircleCheck,
  Info,
  LoaderCircle,
  ShieldX,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react"

import type { SignInStatus } from "@/lib/auth"
import { cn } from "@/lib/utils"

export type FeedbackState = SignInStatus | "loading"

const FEEDBACK: Record<
  FeedbackState,
  { icon: LucideIcon; title: string; text: (hospital: string) => string; tone: string }
> = {
  loading: {
    icon: LoaderCircle,
    title: "Signing in…",
    text: () => "Checking your details.",
    tone: "border-border bg-muted text-foreground [&_svg]:animate-spin",
  },
  invalid: {
    icon: TriangleAlert,
    title: "Invalid email, user ID or password",
    text: () => "Check them and try again.",
    tone: "border-risk-high/40 bg-risk-high/8 text-risk-high-ink",
  },
  unauthorized: {
    icon: ShieldX,
    title: "Unauthorized access",
    text: (hospital) => `This account does not have access to ${hospital}.`,
    tone: "border-risk-high/40 bg-risk-high/8 text-risk-high-ink",
  },
  success: {
    icon: CircleCheck,
    title: "Signed in",
    text: () => "Opening the dashboard…",
    tone: "border-risk-low/40 bg-risk-low/10 text-risk-low-ink",
  },
  unavailable: {
    icon: Info,
    title: "Sign-in is not available yet",
    text: () =>
      "This research prototype has no accounts or authentication: the API offers no sign-in, and data is not separated by hospital. The dashboard is open to anyone who can reach it, so use it only with pseudonymous codes.",
    tone: "border-info-border bg-info text-info-foreground",
  },
}

/** What happened to a sign-in: loading, invalid, unauthorized, success or unavailable. */
export function LoginFeedback({
  state,
  hospital,
  className,
}: {
  state: FeedbackState
  hospital: string
  className?: string
}) {
  const f = FEEDBACK[state]
  return (
    <div
      role={state === "loading" ? "status" : "alert"}
      className={cn("flex gap-3 rounded-lg border p-3 text-sm", f.tone, className)}
    >
      <f.icon className="mt-0.5 size-4 shrink-0" aria-hidden />
      <div className="space-y-0.5">
        <p className="font-medium">{f.title}</p>
        <p className="text-xs opacity-90">{f.text(hospital)}</p>
      </div>
    </div>
  )
}
