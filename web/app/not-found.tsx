import { SearchX } from "lucide-react"

import { AppShell } from "@/components/shell/app-shell"
import { EmptyState } from "@/components/states"

export default function NotFound() {
  // Outside the (app) group, so it brings the shell itself.
  return (
    <AppShell>
      <EmptyState
        icon={SearchX}
        title="Page not found"
        description="The page you asked for does not exist."
        action={{ label: "Back to the dashboard", href: "/" }}
        className="py-16"
      />
    </AppShell>
  )
}
