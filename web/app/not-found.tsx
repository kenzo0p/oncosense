import { SearchX } from "lucide-react"

import { EmptyState } from "@/components/states"

export default function NotFound() {
  return (
    <EmptyState
      icon={SearchX}
      title="Page not found"
      description="The page you asked for does not exist."
      action={{ label: "Back to the dashboard", href: "/" }}
      className="py-16"
    />
  )
}
