"use client"

import { FileArchive, FileScan, UploadCloud, X } from "lucide-react"
import { useId, useRef, useState } from "react"

import { Button } from "@/components/ui/button"
import { acceptAttribute, scanSuffix, type ScanCheck } from "@/lib/ct-form"
import { cn } from "@/lib/utils"

function megabytes(bytes: number): string {
  const mb = bytes / (1024 * 1024)
  return mb >= 10 ? `${mb.toFixed(0)} MB` : `${mb.toFixed(1)} MB`
}

/**
 * A drop zone (and file picker) for one scan: a `.mhd` + `.raw` pair or one file. The
 * parent owns the selection and its check (`checkScanFiles`); file names are shown to
 * the user only, never logged or sent anywhere but the upload itself.
 */
export function ScanDropzone({
  files,
  formats,
  check,
  invalid,
  disabled,
  onAdd,
  onClear,
}: {
  files: readonly File[]
  formats: readonly string[]
  check: ScanCheck | null
  invalid: boolean
  disabled?: boolean
  onAdd: (files: File[]) => void
  onClear: () => void
}) {
  const inputId = useId()
  const hintId = useId()
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)

  return (
    <div className="space-y-2">
      <div
        data-dragging={over || undefined}
        data-invalid={invalid || undefined}
        aria-disabled={disabled || undefined}
        className={cn(
          "flex flex-col items-center justify-center gap-3 rounded-lg border-2 border-dashed p-6 text-center transition-colors",
          "data-dragging:border-primary data-dragging:bg-primary/5",
          "data-invalid:border-destructive",
          disabled && "pointer-events-none opacity-60"
        )}
        onDragEnter={(e) => {
          e.preventDefault()
          setOver(true)
        }}
        onDragOver={(e) => {
          e.preventDefault()
          e.dataTransfer.dropEffect = "copy"
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setOver(false)
        }}
        onDrop={(e) => {
          e.preventDefault()
          setOver(false)
          const dropped = Array.from(e.dataTransfer.files)
          if (dropped.length > 0) onAdd(dropped)
        }}
      >
        <UploadCloud className="size-8 text-muted-foreground" aria-hidden />
        <div className="space-y-1">
          <p className="text-sm font-medium">Drop the scan here</p>
          <p id={hintId} className="text-xs text-muted-foreground">
            A .mhd + .raw pair, or a .zip of one DICOM series
            {formats.some((f) => [".nii", ".nii.gz", ".nrrd", ".mha"].includes(f))
              ? " (or one .nii, .nii.gz, .nrrd or .mha file)"
              : ""}
            . The two files of a pair can be dropped together or one after the other.
          </p>
        </div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => input.current?.click()}
          aria-describedby={hintId}
        >
          Choose files
        </Button>
        <input
          ref={input}
          id={inputId}
          type="file"
          multiple
          className="sr-only"
          tabIndex={-1}
          aria-label="Scan file(s)"
          accept={acceptAttribute(formats)}
          onChange={(e) => {
            const chosen = Array.from(e.target.files ?? [])
            if (chosen.length > 0) onAdd(chosen)
            e.target.value = "" // choosing the same file again still fires
          }}
        />
      </div>

      {files.length > 0 && (
        <div className="rounded-lg border">
          <ul className="divide-y text-sm" aria-label="Selected files">
            {files.map((f) => (
              <li key={`${f.name}-${f.size}`} className="flex items-center gap-2 px-3 py-2">
                {scanSuffix(f.name) === ".zip" ? (
                  <FileArchive className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                ) : (
                  <FileScan className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                )}
                <span className="min-w-0 flex-1 truncate">{f.name}</span>
                <span className="text-xs text-muted-foreground tabular-nums">
                  {megabytes(f.size)}
                </span>
              </li>
            ))}
          </ul>
          <div className="flex items-center justify-between gap-2 border-t px-3 py-2 text-xs">
            <span
              className={cn(check?.ok ? "text-muted-foreground" : "text-destructive")}
              aria-live="polite"
            >
              {check === null
                ? ""
                : check.ok
                  ? `${check.kind === "metaimage" ? "MetaImage pair" : check.kind === "zip" ? "Zip archive" : "One scan file"}, ${check.megabytes.toFixed(1)} MB`
                  : check.message}
            </span>
            <Button type="button" variant="ghost" size="xs" onClick={onClear} disabled={disabled}>
              <X aria-hidden /> Clear
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}
