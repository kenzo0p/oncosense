"use client"

import { useQuery, useQueryClient } from "@tanstack/react-query"
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Hand,
  Layers,
  Maximize,
  Minimize,
  Minus,
  Plus,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-react"
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react"

import { QueryError } from "@/components/states"
import { Button } from "@/components/ui/button"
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
import { cn } from "@/lib/utils"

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
        className="relative w-full overflow-hidden rounded-lg border border-border/60 bg-black outline-none focus-visible:ring-3 focus-visible:ring-ring/50 data-[pannable=true]:cursor-grab data-[panning=true]:cursor-grabbing"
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

type OnView = (change: Partial<View> | ((v: View) => Partial<View>)) => void

/** A section of the right-hand panel. */
function Panel({
  title,
  icon: Icon,
  children,
}: {
  title: string
  icon: typeof Layers
  children: React.ReactNode
}) {
  return (
    <section className="space-y-4 rounded-xl border bg-card p-4">
      <h3 className="flex items-center gap-2 text-sm font-semibold">
        <Icon className="size-4 text-primary" aria-hidden /> {title}
      </h3>
      {children}
    </section>
  )
}

/** Grad-CAM on or off, its opacity and its legend. */
function VisualizationPanel({ data, view, onView }: { data: Slices; view: View; onView: OnView }) {
  return (
    <Panel title="Visualization" icon={Layers}>
      <div className="flex items-center justify-between gap-3">
        <Label htmlFor="heatmap-toggle">Grad-CAM heatmap</Label>
        <button
          id="heatmap-toggle"
          type="button"
          role="switch"
          aria-checked={view.showHeatmap}
          onClick={() => onView((v) => ({ showHeatmap: !v.showHeatmap }))}
          className={cn(
            "relative inline-flex h-6 w-11 shrink-0 items-center rounded-full border transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50",
            view.showHeatmap ? "border-primary bg-primary" : "border-border bg-muted"
          )}
        >
          <span
            aria-hidden
            className={cn(
              "inline-block size-4.5 rounded-full bg-white shadow transition-transform",
              view.showHeatmap ? "translate-x-5.5" : "translate-x-0.5"
            )}
          />
        </button>
      </div>
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <Label htmlFor="heatmap-opacity">Heatmap opacity</Label>
          <span className="text-sm text-muted-foreground tabular-nums">{view.opacity}%</span>
        </div>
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
      </div>
      <div className="space-y-1.5">
        <p className="text-xs font-medium">{HEATMAP_CAPTION}</p>
        <div aria-hidden className="h-2 w-full rounded-full" style={{ background: INFERNO }} />
        <div className="flex justify-between text-xs text-muted-foreground">
          <span>Least</span>
          <span>Most</span>
        </div>
        <p className="text-xs text-muted-foreground">{data.interpretation}</p>
      </div>
    </Panel>
  )
}

const PAN_STEP = 0.1 // of the canvas size

/** Zoom, pan, nodule centre and reset. */
function ViewerControls({
  data,
  view,
  onView,
  fullscreen,
  onFullscreen,
}: {
  data: Slices
  view: View
  onView: OnView
  fullscreen: boolean
  onFullscreen: () => void
}) {
  const atMin = view.zoom <= ZOOM_LEVELS[0]
  const atMax = view.zoom >= ZOOM_LEVELS.at(-1)!
  const pan = (dx: number, dy: number) =>
    onView((v) => ({ pan: clampPan({ x: v.pan.x + dx, y: v.pan.y + dy }, v.zoom) }))
  const zoomed = view.zoom > 1
  return (
    <Panel title="Viewer controls" icon={SlidersHorizontal}>
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm">Zoom</span>
        <div className="flex items-center gap-1.5">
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
          <span className="w-9 text-center text-sm tabular-nums" aria-live="polite">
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
        </div>
      </div>
      <div className="space-y-2">
        <div className="flex items-center gap-2 text-sm">
          <Hand className="size-4 text-muted-foreground" aria-hidden /> Pan
        </div>
        <div className="grid w-fit grid-cols-3 gap-1" role="group" aria-label="Pan">
          <span />
          <Button
            variant="outline"
            size="icon-sm"
            aria-label="Move the view up"
            disabled={!zoomed}
            onClick={() => pan(0, PAN_STEP)}
          >
            <ArrowUp aria-hidden />
          </Button>
          <span />
          <Button
            variant="outline"
            size="icon-sm"
            aria-label="Move the view left"
            disabled={!zoomed}
            onClick={() => pan(PAN_STEP, 0)}
          >
            <ArrowLeft aria-hidden />
          </Button>
          <span />
          <Button
            variant="outline"
            size="icon-sm"
            aria-label="Move the view right"
            disabled={!zoomed}
            onClick={() => pan(-PAN_STEP, 0)}
          >
            <ArrowRight aria-hidden />
          </Button>
          <span />
          <Button
            variant="outline"
            size="icon-sm"
            aria-label="Move the view down"
            disabled={!zoomed}
            onClick={() => pan(0, -PAN_STEP)}
          >
            <ArrowDown aria-hidden />
          </Button>
          <span />
        </div>
        <p className="text-xs text-muted-foreground">
          {zoomed ? "Or drag the image." : "Zoom in to pan."}
        </p>
      </div>
      <div className="grid gap-2">
        <Button
          variant="outline"
          size="sm"
          className="justify-start"
          onClick={() => onView({ index: data.centre_index })}
          disabled={view.index === data.centre_index}
        >
          <Crosshair aria-hidden /> Nodule centre
        </Button>
        <Button
          variant="outline"
          size="sm"
          className="justify-start"
          disabled={atMin && view.pan.x === 0 && view.pan.y === 0}
          onClick={() => onView({ zoom: 1, pan: { x: 0, y: 0 } })}
        >
          <RotateCcw aria-hidden /> Reset view
        </Button>
        <Button variant="outline" size="sm" className="justify-start" onClick={onFullscreen}>
          {fullscreen ? <Minimize aria-hidden /> : <Maximize aria-hidden />}
          {fullscreen ? "Exit full screen" : "Full screen"}
        </Button>
      </div>
    </Panel>
  )
}

/** Previous, slider, next and where you are. */
function SliceBar({
  plane,
  data,
  view,
  onView,
}: {
  plane: Plane
  data: Slices
  view: View
  onView: OnView
}) {
  const last = Math.max(0, data.n_slices - 1)
  return (
    <div className="flex items-center gap-3 border-t px-4 py-3">
      <Button
        variant="outline"
        size="icon-sm"
        aria-label="Previous slice"
        disabled={view.index <= 0}
        onClick={() => onView((v) => ({ index: clampSlice(v.index - 1, data.n_slices) }))}
      >
        <ChevronLeft aria-hidden />
      </Button>
      <Slider
        id="slice-index"
        min={0}
        max={last}
        step={1}
        value={[view.index]}
        onValueChange={([v]) => onView({ index: v })}
        aria-label="Slice"
        className="flex-1"
      />
      <Button
        variant="outline"
        size="icon-sm"
        aria-label="Next slice"
        disabled={view.index >= last}
        onClick={() => onView((v) => ({ index: clampSlice(v.index + 1, data.n_slices) }))}
      >
        <ChevronRight aria-hidden />
      </Button>
      <span className="min-w-28 text-right text-xs text-muted-foreground tabular-nums">
        {humanize(plane)} · {view.index + 1} / {data.n_slices}
      </span>
    </div>
  )
}

const DEFAULT_VIEW: Omit<View, "index"> = {
  opacity: 55,
  showHeatmap: true,
  zoom: 1,
  pan: { x: 0, y: 0 },
}

function subscribeFullscreen(onChange: () => void) {
  document.addEventListener("fullscreenchange", onChange)
  return () => document.removeEventListener("fullscreenchange", onChange)
}

const PANEL_ID = "slice-viewer-panel"

/** Whether the viewer panel is full screen, and a toggle (one viewer per page). */
function useFullscreen() {
  const active = useSyncExternalStore(
    subscribeFullscreen,
    () => document.fullscreenElement?.id === PANEL_ID,
    () => false
  )
  const toggle = useCallback(() => {
    if (document.fullscreenElement) void document.exitFullscreen?.()
    else void document.getElementById(PANEL_ID)?.requestFullscreen?.()
  }, [])
  return [active, toggle] as const
}

/**
 * One nodule's patch, slice by slice, on a canvas with its Grad-CAM heatmap on top: the
 * workspace's centre panel (plane tabs, viewer, slice bar) and its right-hand panel
 * (visualization and viewer controls), as two siblings for the workspace grid.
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
  const [fullscreen, toggleFullscreen] = useFullscreen()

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

  const onView = useCallback<OnView>(
    (change) => {
      const current: View = { ...settings, index }
      const next = typeof change === "function" ? change(current) : change
      const { index: newIndex, ...rest } = next
      if (newIndex !== undefined) setIndices((m) => ({ ...m, [key]: newIndex }))
      if (Object.keys(rest).length > 0) setSettings((s) => ({ ...s, ...rest }))
    },
    [settings, index, key]
  )

  return (
    <>
      <section
        id={PANEL_ID}
        aria-labelledby="slice-viewer-title"
        className="flex min-w-0 flex-col overflow-hidden rounded-xl border bg-card"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-3">
          <div className="min-w-0">
            <h2 id="slice-viewer-title" className="truncate text-sm font-semibold">
              Nodule {nodule}: slices and Grad-CAM
            </h2>
            <p className="text-xs text-muted-foreground">
              The patch the model scored, with its Grad-CAM heatmap on top.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Tabs value={plane} onValueChange={(v) => setPlane(v as Plane)}>
              <TabsList aria-label="Plane">
                {PLANES.map((p) => (
                  <TabsTrigger
                    key={p}
                    value={p}
                    className="data-[state=active]:bg-primary! data-[state=active]:text-primary-foreground!"
                  >
                    {humanize(p)}
                  </TabsTrigger>
                ))}
              </TabsList>
            </Tabs>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label={fullscreen ? "Exit full screen" : "Full screen viewer"}
              onClick={toggleFullscreen}
            >
              {fullscreen ? <Minimize aria-hidden /> : <Maximize aria-hidden />}
            </Button>
          </div>
        </div>
        {slices.isPending ? (
          <div
            className="flex flex-1 items-center justify-center p-4"
            aria-busy="true"
            aria-label="Loading slices"
          >
            <Skeleton className="aspect-square w-full max-w-[min(100%,54vh)]" />
          </div>
        ) : slices.isError ? (
          <div className="p-4">
            <QueryError
              error={slices.error}
              title="Could not load the slices"
              onRetry={() => slices.refetch()}
            />
          </div>
        ) : (
          <>
            <div className="flex flex-1 items-center justify-center bg-background/60 p-4">
              <div
                className="w-full"
                style={{
                  maxWidth: fullscreen ? "min(100%, calc(100vh - 10rem))" : "min(100%, 54vh)",
                }}
              >
                <SliceCanvas
                  jobId={jobId}
                  nodule={nodule}
                  plane={plane}
                  data={slices.data}
                  view={view}
                  onView={onView}
                />
              </div>
            </div>
            <SliceBar plane={plane} data={slices.data} view={view} onView={onView} />
          </>
        )}
      </section>
      <aside className="space-y-4" aria-label="Viewer settings">
        {slices.data ? (
          <>
            <VisualizationPanel data={slices.data} view={view} onView={onView} />
            <ViewerControls
              data={slices.data}
              view={view}
              onView={onView}
              fullscreen={fullscreen}
              onFullscreen={toggleFullscreen}
            />
          </>
        ) : (
          <Skeleton className="h-64 w-full rounded-xl" />
        )}
      </aside>
    </>
  )
}
