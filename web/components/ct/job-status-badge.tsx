import { CircleCheck, CircleX, Clock, LoaderCircle } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import type { JobStatus } from "@/lib/api/endpoints"

const STATUS: Record<JobStatus, { label: string; icon: typeof Clock; className: string }> = {
  queued: { label: "Queued", icon: Clock, className: "" },
  running: { label: "Running", icon: LoaderCircle, className: "[&>svg]:animate-spin" },
  done: {
    label: "Done",
    icon: CircleCheck,
    className: "border-risk-low/40 bg-risk-low/15 text-risk-low-ink",
  },
  failed: { label: "Failed", icon: CircleX, className: "" },
}

export function JobStatusBadge({ status }: { status: JobStatus }) {
  const s = STATUS[status]
  return (
    <Badge
      variant={status === "failed" ? "destructive" : status === "done" ? "secondary" : "outline"}
      className={s.className}
    >
      <s.icon aria-hidden /> {s.label}
    </Badge>
  )
}
