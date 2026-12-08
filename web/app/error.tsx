"use client"

import { RefreshCw, ServerCrash } from "lucide-react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"

export default function ErrorPage({ error, retry }: { error: unknown; retry: () => void }) {
  const message =
    error instanceof Error && error.message ? error.message : "An unexpected error occurred."
  return (
    <Alert variant="destructive">
      <ServerCrash aria-hidden />
      <AlertTitle>Something went wrong on this page</AlertTitle>
      <AlertDescription>
        <p>{message}</p>
        <Button size="sm" variant="outline" className="mt-2" onClick={() => retry()}>
          <RefreshCw aria-hidden /> Try again
        </Button>
      </AlertDescription>
    </Alert>
  )
}
