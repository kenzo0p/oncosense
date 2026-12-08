"use client"

import { useQuery } from "@tanstack/react-query"
import { ArrowLeft, ClipboardPlus, ScanLine, UserRoundX } from "lucide-react"
import Link from "next/link"

import { RiskHistoryChart, ChartData } from "@/components/charts"
import { DataItem } from "@/components/metric"
import { PageHeader } from "@/components/page-header"
import { RiskBadge } from "@/components/risk-badge"
import { CardSkeleton, EmptyState, QueryError } from "@/components/states"
import { JobStatusBadge } from "@/components/ct/job-status-badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { isApiError } from "@/lib/api/client"
import { patientQuery, statsQuery } from "@/lib/api/queries"
import { formatDate, formatDateTime, formatPercent, formatSex } from "@/lib/format"

const STAGE: Record<string, string> = { ctnodule: "Nodule model", ct: "Whole-scan model" }

export function PatientDetailView({ id }: { id: number }) {
  const query = useQuery({ ...patientQuery(id), enabled: Number.isInteger(id) && id > 0 })
  const stats = useQuery(statsQuery())

  if (!Number.isInteger(id) || id <= 0 || (isApiError(query.error) && query.error.status === 404)) {
    return (
      <EmptyState
        icon={UserRoundX}
        title="No such patient"
        description="The patient may have been removed, or the link is wrong."
        action={{ label: "All patients", href: "/patients", icon: ArrowLeft }}
        className="py-16"
      />
    )
  }
  if (query.isPending) {
    return (
      <div className="space-y-6">
        <CardSkeleton lines={2} />
        <CardSkeleton chart />
      </div>
    )
  }
  if (query.isError) {
    return (
      <QueryError
        error={query.error}
        title="Could not load this patient"
        onRetry={() => query.refetch()}
      />
    )
  }
  const { patient, assessments, ct_jobs: jobs } = query.data
  const newestFirst = [...assessments].sort((a, b) => b.created_at.localeCompare(a.created_at))
  const history = [...newestFirst].reverse().map((a) => ({
    created_at: a.created_at,
    risk: a.risk,
    label: formatDate(a.created_at),
  }))
  const code = encodeURIComponent(patient.code)
  return (
    <>
      <PageHeader
        title={patient.code}
        description="Pseudonymous patient code. Assessments and CT analyses recorded under it."
        actions={
          <>
            <Button asChild variant="outline">
              <Link href={`/ct?patient=${code}`}>
                <ScanLine aria-hidden /> Upload CT
              </Link>
            </Button>
            <Button asChild>
              <Link href={`/assessments/new?patient=${code}`}>
                <ClipboardPlus aria-hidden /> New assessment
              </Link>
            </Button>
          </>
        }
      />
      <div className="space-y-6">
        <Card>
          <CardContent>
            <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <DataItem label="Age">{patient.age ?? "—"}</DataItem>
              <DataItem label="Sex">{formatSex(patient.sex)}</DataItem>
              <DataItem label="Added">{formatDate(patient.created_at)}</DataItem>
              <DataItem label="Latest predicted risk">
                {newestFirst[0] ? (
                  <RiskBadge risk={newestFirst[0].risk} band={newestFirst[0].risk_band} />
                ) : (
                  "Not assessed"
                )}
              </DataItem>
            </dl>
          </CardContent>
        </Card>

        {history.length >= 2 && (
          <Card>
            <CardHeader>
              <CardTitle>Predicted risk over time</CardTitle>
              <CardDescription>
                The risk each assessment reported (fused when it had a CT score)
              </CardDescription>
            </CardHeader>
            <CardContent>
              <RiskHistoryChart points={history} cutoffs={stats.data?.risk_band_cutoffs ?? null} />
              <ChartData
                caption="Predicted risk by assessment"
                columns={["Assessed", "Predicted risk"]}
                rows={history.map((h) => [formatDateTime(h.created_at), formatPercent(h.risk)])}
              />
            </CardContent>
          </Card>
        )}

        <Card>
          <CardHeader>
            <CardTitle>Assessments</CardTitle>
            <CardDescription>Newest first</CardDescription>
          </CardHeader>
          <CardContent>
            {newestFirst.length === 0 ? (
              <EmptyState
                icon={ClipboardPlus}
                title="No assessments yet"
                action={{
                  label: "New assessment",
                  href: `/assessments/new?patient=${code}`,
                  icon: ClipboardPlus,
                }}
              />
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Assessed</TableHead>
                    <TableHead>Predicted risk</TableHead>
                    <TableHead className="text-right">Clinical</TableHead>
                    <TableHead className="hidden text-right md:table-cell">PLCOm2012</TableHead>
                    <TableHead className="text-right">CT score</TableHead>
                    <TableHead className="hidden text-right sm:table-cell">Fused</TableHead>
                    <TableHead className="hidden lg:table-cell">Model version</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {newestFirst.map((a) => (
                    <TableRow key={a.id}>
                      <TableCell className="whitespace-nowrap text-muted-foreground">
                        <Link
                          href={`/assessments/${a.id}`}
                          className="underline-offset-4 hover:text-foreground hover:underline"
                        >
                          {formatDateTime(a.created_at)}
                        </Link>
                      </TableCell>
                      <TableCell>
                        <RiskBadge risk={a.risk} band={a.risk_band} />
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {formatPercent(a.clinical_risk)}
                      </TableCell>
                      <TableCell className="hidden text-right tabular-nums md:table-cell">
                        {formatPercent(a.plco_risk)}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {formatPercent(a.ct_score)}
                      </TableCell>
                      <TableCell className="hidden text-right tabular-nums sm:table-cell">
                        {formatPercent(a.fused_risk)}
                      </TableCell>
                      <TableCell className="hidden max-w-56 truncate text-xs text-muted-foreground lg:table-cell">
                        {a.model_version}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>CT analyses</CardTitle>
            <CardDescription>Uploaded scans and their results</CardDescription>
          </CardHeader>
          <CardContent>
            {jobs.length === 0 ? (
              <EmptyState
                icon={ScanLine}
                title="No CT scans yet"
                action={{ label: "Upload CT", href: `/ct?patient=${code}`, icon: ScanLine }}
              />
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Uploaded</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead className="hidden sm:table-cell">Model</TableHead>
                    <TableHead className="text-right">CT score</TableHead>
                    <TableHead className="text-right">Result</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {jobs.map((j) => (
                    <TableRow key={j.job_id}>
                      <TableCell className="whitespace-nowrap text-muted-foreground">
                        {formatDateTime(j.created_at)}
                      </TableCell>
                      <TableCell>
                        <JobStatusBadge status={j.status} />
                      </TableCell>
                      <TableCell className="hidden sm:table-cell">
                        {STAGE[j.stage ?? ""] ?? j.stage ?? "—"}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {formatPercent(j.patient_ct_score)}
                      </TableCell>
                      <TableCell className="text-right">
                        <Button asChild variant="ghost" size="sm">
                          <Link href={`/ct/${j.job_id}`}>Open</Link>
                        </Button>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>
      </div>
    </>
  )
}
