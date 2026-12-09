"use client"

import { useQuery, useQueryClient } from "@tanstack/react-query"
import { Crosshair, Eye, EyeOff, Minus, Plus, RotateCcw } from "lucide-react"
import { useCallback, useEffect, useRef, useState } from "react"

import { QueryError } from "@/components/states"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { PLANES, type Plane, type Slices } from "@/lib/api/endpoints"
import { ctSlicesQuery } from "@/lib/api/queries"
import { decodeStack, stackKey, type DecodedStack } from "@/lib/ct-images"
import {
  clampPan,
  clampSlice,
  sliceStepForKey,
  sliceStepForWheel,
  stepZoom,
  ZOOM_LEVELS,
} from "@/lib/ct-job"
import { humanize } from "@/lib/format"

// The API's heatmaps use the inferno colour map (`heatmap_encoding`): its legend.
const INFERNO = "linear-gradient(to right, #000004, #420a68, #932667, #dd513a, #fca50a, #fcffa4)"
export const HEATMAP_CAPTION = "Regions that most influenced the model's score"

interface View {
  index: number
  opacity: number // 0-100
  showHeatmap: boolean
  zoom: number
  pan: { x: number; y: number } // fraction of the canvas size (see clampPan)
}

/** Draw one slice and (optionally) its heatmap, zoomed and panned, filling the canvas. */
function drawSlice(
  canvas: HTMLCanvasElement,
  images: DecodedStack,
  view: View,
  size: { width: number; height: number }
) {
  const ctx = canvas.getContext("2d")
  if (!ctx) return
  const dpr = window.devicePixelRatio || 1
  const width = Math.max(1, Math.round(size.width * dpr))
  const height = Math.max(1, Math.round(size.height * dpr))
  if (canvas.width !== width) canvas.width = width
  if (canvas.height !== height) canvas.height = height
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.fillStyle = "#000"
  ctx.fillRect(0, 0, width, height)
  const slice = images.slices[view.index]
  if (!slice) return
  const w = width * view.zoom
  const h = height * view.zoom
  const x = (width - w) / 2 + view.pan.x * width
  const y = (height - h) / 2 + view.pan.y * height
  ctx.imageSmoothingEnabled = false // show the model's voxels as they are
  ctx.globalAlpha = 1
  ctx.drawImage(slice, x, y, w, h)
  const heatmap = images.heatmaps[view.index]
  if (view.showHeatmap && heatmap && view.opacity > 0) {
    ctx.globalAlpha = view.opacity / 100
    ctx.drawImage(heatmap, x, y, w, h)
    ctx.globalAlpha = 1
  }
}

function useElementSize(ref: React.RefObject<HTMLElement | null>) {
  const [size, setSize] = useState({ width: 0, height: 0 })
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const measure = () => setSize({ width: el.clientWidth, height: el.clientHeight })
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    return () => observer.disconnect()
  }, [ref])
  return size
}

function SliceCanvas({
  jobId,
  nodule,
  plane,
  data,
  view,
  onView,
}: {
  jobId: string
  nodule: number
  plane: Plane
  data: Slices
  view: View
  onView: (change: Partial<View> | ((v: View) => Partial<View>)) => void
}) {
  const box = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const size = useElementSize(box)
  const key = stackKey(jobId, nodule, plane)
  const [decoded, setDecoded] = useState<{
    key: string
    images: DecodedStack | null
    error: string | null
  } | null>(null)
  const count = data.n_slices

  useEffect(() => {
    let live = true
    decodeStack(jobId, nodule, plane, data).then(
      (images) => live && setDecoded({ key, images, error: null }),
      () =>
        live && setDecoded({ key, images: null, error: "The slice images could not be decoded" })
    )
    return () => {
      live = false
    }
  }, [jobId, nodule, plane, data, key])

  // Until this stack is decoded the canvas keeps the previous picture (no flash).
  const current = decoded?.key === key ? decoded : null
  const images = current?.images ?? null
  const decodeError = current?.error ?? null
  useEffect(() => {
    if (canvas.current && images && size.width > 0) drawSlice(canvas.current, images, view, size)
  }, [images, view, size])

  // The wheel moves through slices; it needs a non-passive listener to stop the page scrolling.
  const latest = useRef({ count, onView })
  useEffect(() => {
    latest.current = { count, onView }
  })
  useEffect(() => {
    const el = box.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      const step = sliceStepForWheel(e.deltaY)
      if (step === 0) return
      e.preventDefault()
      const { count: n, onView: set } = latest.current
      set((v) => ({ index: clampSlice(v.index + step, n) }))
    }
    el.addEventListener("wheel", onWheel, { passive: false })
    return () => el.removeEventListener("wheel", onWheel)
  }, [])

  const drag = useRef<{ x: number; y: number; pan: { x: number; y: number } } | null>(null)

  return (
    <div className="space-y-2">
      <div
        ref={box}
        tabIndex={0}
        role="group"
        aria-roledescription="slice viewer"
        aria-label={`${humanize(plane)} slice ${view.index + 1} of ${count}, nodule ${nodule}. Arrow keys or the mouse wheel change the slice; plus and minus zoom.`}
        className="relative w-full overflow-hidden rounded-lg border bg-black outline-none focus-visible:ring-3 focus-visible:ring-ring/50 data-[pannable=true]:cursor-grab data-[panning=true]:cursor-grabbing"
        data-pannable={view.zoom > 1}
        style={{ aspectRatio: `${data.width} / ${data.height}`, touchAction: "none" }}
        onKeyDown={(e) => {
          const step = sliceStepForKey(e.key, count)
          if (step !== null) {
            e.preventDefault()
            onView((v) => ({ index: clampSlice(v.index + step, count) }))
          } else if (e.key === "+" || e.key === "=") {
            e.preventDefault()
            onView((v) => ({ zoom: stepZoom(v.zoom, 1) }))
          } else if (e.key === "-" || e.key === "_") {
            e.preventDefault()
            onView((v) => {
              const zoom = stepZoom(v.zoom, -1)
              return { zoom, pan: clampPan(v.pan, zoom) }
            })
          } else if (e.key === "Home") {
            e.preventDefault()
            onView({ index: data.centre_index })
          }
        }}
        onPointerDown={(e) => {
          if (view.zoom <= 1) return
          e.currentTarget.setPointerCapture(e.pointerId)
          e.currentTarget.dataset.panning = "true"
          drag.current = { x: e.clientX, y: e.clientY, pan: view.pan }
        }}
        onPointerMove={(e) => {
          const start = drag.current
          if (!start) return
          if (size.width === 0 || size.height === 0) return
          const pan = {
            x: start.pan.x + (e.clientX - start.x) / size.width,
            y: start.pan.y + (e.clientY - start.y) / size.height,
          }
          onView((v) => ({ pan: clampPan(pan, v.zoom) }))
        }}
        onPointerUp={(e) => {
          drag.current = null
          delete e.currentTarget.dataset.panning
        }}
        onPointerCancel={(e) => {
          drag.current = null
          delete e.currentTarget.dataset.panning
        }}
      >
        <canvas
          ref={canvas}
          className="absolute inset-0 size-full"
          role="img"
          aria-label={`${humanize(plane)} CT slice ${view.index + 1} of ${count}${view.showHeatmap ? " with the Grad-CAM heatmap" : ""}`}
        />
        {!decoded && !decodeError && <Skeleton className="absolute inset-0 rounded-none" />}
        {decodeError && (
          <p className="absolute inset-0 flex items-center justify-center p-4 text-center text-sm text-white">
            {decodeError}
          </p>
        )}
      </div>
      <p className="text-xs text-muted-foreground">
        {humanize(plane)} slice {view.index + 1} of {count}
        {data.voxel_mm !== null && ` · ${data.voxel_mm} mm voxels`} · zoom {view.zoom}×
      </p>
    </div>
  )
}

function Controls({
  data,
  view,
  onView,
}: {
  data: Slices
  view: View
  onView: (change: Partial<View> | ((v: View) => Partial<View>)) => void
}) {
  const atMin = view.zoom <= ZOOM_LEVELS[0]
  const atMax = view.zoom >= ZOOM_LEVELS.at(-1)!
  return (
    <div className="space-y-6">
      <div className="space-y-3">
        <div className="flex items-center justify-between">
          <Label htmlFor="slice-index">Slice</Label>
          <span className="text-sm text-muted-foreground tabular-nums">
            {view.index + 1} / {data.n_slices}
          </span>
        </div>
        <Slider
          id="slice-index"
          min={0}
          max={Math.max(0, data.n_slices - 1)}
          step={1}
          value={[view.index]}
          onValueChange={([v]) => onView({ index: v })}
          aria-label="Slice"
        />
        <Button
          variant="outline"
          size="sm"
          onClick={() => onView({ index: data.centre_index })}
          disabled={view.index === data.centre_index}
        >
          <Crosshair aria-hidden /> Nodule centre
        </Button>
      </div>

      <div className="space-y-3">
        <div className="flex items-center justify-between gap-2">
          <Label htmlFor="heatmap-opacity">Heatmap</Label>
          <Button
            variant="outline"
            size="sm"
            aria-pressed={view.showHeatmap}
            onClick={() => onView((v) => ({ showHeatmap: !v.showHeatmap }))}
          >
            {view.showHeatmap ? <Eye aria-hidden /> : <EyeOff aria-hidden />}
            {view.showHeatmap ? "On" : "Off"}
          </Button>
        </div>
        <div className="flex items-center gap-3">
          <Slider
            id="heatmap-opacity"
            min={0}
            max={100}
            step={5}
            value={[view.opacity]}
            disabled={!view.showHeatmap}
            onValueChange={([v]) => onView({ opacity: v })}
            aria-label="Heatmap opacity"
          />
          <span className="w-10 text-right text-sm text-muted-foreground tabular-nums">
            {view.opacity}%
          </span>
        </div>
      </div>

      <div className="space-y-3">
        <Label>Zoom</Label>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="icon-sm"
            aria-label="Zoom out"
            disabled={atMin}
            onClick={() =>
              onView((v) => {
                const zoom = stepZoom(v.zoom, -1)
                return { zoom, pan: clampPan(v.pan, zoom) }
              })
            }
          >
            <Minus aria-hidden />
          </Button>
          <span className="w-10 text-center text-sm tabular-nums" aria-live="polite">
            {view.zoom}×
          </span>
          <Button
            variant="outline"
            size="icon-sm"
            aria-label="Zoom in"
            disabled={atMax}
            onClick={() => onView((v) => ({ zoom: stepZoom(v.zoom, 1) }))}
          >
            <Plus aria-hidden />
          </Button>
          <Button
            variant="ghost"
            size="sm"
            disabled={atMin && view.pan.x === 0 && view.pan.y === 0}
            onClick={() => onView({ zoom: 1, pan: { x: 0, y: 0 } })}
          >
            <RotateCcw aria-hidden /> Reset
          </Button>
        </div>
        <p className="text-xs text-muted-foreground">
          Drag the image to move around when zoomed in.
        </p>
      </div>

      <div className="space-y-2">
        <p className="text-sm font-medium">{HEATMAP_CAPTION}</p>
        <div
          aria-hidden
          className="h-2.5 w-full max-w-64 rounded-full"
          style={{ background: INFERNO }}
        />
        <div className="flex max-w-64 justify-between text-xs text-muted-foreground">
          <span>Least</span>
          <span>Most</span>
        </div>
        <p className="text-xs text-muted-foreground">{data.interpretation}</p>
      </div>
    </div>
  )
}

const DEFAULT_VIEW: Omit<View, "index"> = {
  opacity: 55,
  showHeatmap: true,
  zoom: 1,
  pan: { x: 0, y: 0 },
}

/**
 * One nodule's patch, slice by slice, on a canvas with its Grad-CAM heatmap on top.
 * Every plane of the nodule is fetched at once and kept (query + decoded images), so
 * switching plane or going back to a nodule is instant; each stack remembers its slice.
 */
export function SliceViewer({ jobId, nodule }: { jobId: string; nodule: number }) {
  const queryClient = useQueryClient()
  const [plane, setPlane] = useState<Plane>("axial")
  const slices = useQuery(ctSlicesQuery(jobId, nodule, plane))
  const [settings, setSettings] = useState(DEFAULT_VIEW)
  const [indices, setIndices] = useState<Record<string, number>>({})
  const key = stackKey(jobId, nodule, plane)

  // Fetch and decode the other planes in the background.
  useEffect(() => {
    for (const p of PLANES) {
      void queryClient
        .fetchQuery(ctSlicesQuery(jobId, nodule, p))
        .then((data) => decodeStack(jobId, nodule, p, data))
        .catch(() => undefined) // the viewer shows the error when that plane is opened
    }
  }, [queryClient, jobId, nodule])

  const data = slices.data
  const index = data ? clampSlice(indices[key] ?? data.centre_index, data.n_slices) : 0
  const view: View = { ...settings, index }

  const onView = useCallback(
    (change: Partial<View> | ((v: View) => Partial<View>)) => {
      const current: View = { ...settings, index }
      const next = typeof change === "function" ? change(current) : change
      const { index: newIndex, ...rest } = next
      if (newIndex !== undefined) setIndices((m) => ({ ...m, [key]: newIndex }))
      if (Object.keys(rest).length > 0) setSettings((s) => ({ ...s, ...rest }))
    },
    [settings, index, key]
  )

  return (
    <Card>
      <CardHeader>
        <CardTitle>Nodule {nodule}: slices and Grad-CAM</CardTitle>
        <CardDescription>
          The patch the model scored, with its Grad-CAM heatmap drawn on top.
        </CardDescription>
        <CardAction>
          <Tabs value={plane} onValueChange={(v) => setPlane(v as Plane)}>
            <TabsList aria-label="Plane">
              {PLANES.map((p) => (
                <TabsTrigger key={p} value={p}>
                  {humanize(p)}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
        </CardAction>
      </CardHeader>
      <CardContent>
        {slices.isPending ? (
          <div
            className="grid gap-6 md:grid-cols-[minmax(0,1fr)_minmax(0,18rem)]"
            aria-busy="true"
            aria-label="Loading slices"
          >
            <Skeleton className="aspect-square w-full max-w-[32rem]" />
            <div className="space-y-3">
              <Skeleton className="h-4 w-40" />
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-3/4" />
            </div>
          </div>
        ) : slices.isError ? (
          <QueryError
            error={slices.error}
            title="Could not load the slices"
            onRetry={() => slices.refetch()}
          />
        ) : (
          <div className="grid items-start gap-6 md:grid-cols-[minmax(0,1fr)_minmax(0,18rem)]">
            <div className="w-full max-w-[32rem]">
              <SliceCanvas
                jobId={jobId}
                nodule={nodule}
                plane={plane}
                data={slices.data}
                view={view}
                onView={onView}
              />
            </div>
            <Controls data={slices.data} view={view} onView={onView} />
          </div>
        )}
      </CardContent>
    </Card>
  )
}
