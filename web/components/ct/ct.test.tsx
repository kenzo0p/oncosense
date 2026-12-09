import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { api, type CTJob, type Slices } from "@/lib/api/endpoints"

import { CtJobView } from "./ct-job-view"
import { NoduleTable } from "./nodule-table"
import { HEATMAP_CAPTION, SliceViewer } from "./slice-viewer"

// Decoding PNGs needs a browser; stand-in images are enough for the drawing logic.
vi.mock("@/lib/ct-images", () => ({
  stackKey: (job: string, nodule: number, plane: string) => `${job}/${nodule}/${plane}`,
  decodeStack: (_job: string, _nodule: number, _plane: string, data: Slices) =>
    Promise.resolve({
      slices: data.slices.map((s) => ({ src: `slice:${s}` })),
      heatmaps: data.heatmaps.map((h) => ({ src: `heat:${h}` })),
    }),
}))

const JOB_ID = "0123456789abcdef0123456789abcdef"

// A made-up job (no real patient, scan or run behind it).
function job(over: Partial<CTJob> = {}): CTJob {
  return {
    notice: null,
    disclaimer: "Research prototype, not for clinical use.",
    job_id: JOB_ID,
    patient_id: 3,
    patient_code: "T-1",
    status: "done",
    progress: 1,
    error: null,
    created_at: "2026-12-01T10:00:00Z",
    updated_at: "2026-12-01T10:01:00Z",
    stage: "ctnodule",
    run: "20261201-000000_test_nodules",
    nodules: [
      { id: 1, x: 10, y: -20, z: 30, diameter_mm: 6.5, malignancy_prob: 0.2 },
      { id: 2, x: -5, y: 0, z: 12.5, diameter_mm: null, malignancy_prob: 0.7 },
    ],
    patient_ct_score: 0.7,
    patient_score_rule: "highest nodule probability",
    slices_available: true,
    status_url: `/api/ct/jobs/${JOB_ID}`,
    ...over,
  } as CTJob
}

function slices(nodule: number, plane: string): Slices {
  return {
    notice: null,
    disclaimer: "Research prototype.",
    job_id: JOB_ID,
    nodule,
    plane,
    n_slices: 5,
    centre_index: 2,
    width: 32,
    height: 32,
    scale: 4,
    voxel_mm: 0.7,
    slices: ["a", "b", "c", "d", "e"].map((s) => `${nodule}${plane}${s}`),
    heatmaps: ["a", "b", "c", "d", "e"].map((s) => `${nodule}${plane}${s}`),
    heatmap_encoding: "RGBA PNG",
    orientation: "first array row at the bottom",
    interpretation: "Bright regions are associated with higher predicted risk.",
  } as Slices
}

function withClient(ui: React.ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
}

interface FakeContext {
  drawImage: ReturnType<typeof vi.fn>
  alphas: number[]
  globalAlpha: number
}

let ctx: FakeContext

beforeEach(() => {
  const alphas: number[] = []
  ctx = {
    alphas,
    globalAlpha: 1,
    drawImage: vi.fn(function (this: FakeContext) {
      alphas.push(ctx.globalAlpha)
    }),
  }
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    get globalAlpha() {
      return ctx.globalAlpha
    },
    set globalAlpha(v: number) {
      ctx.globalAlpha = v
    },
    drawImage: ctx.drawImage,
    setTransform: vi.fn(),
    fillRect: vi.fn(),
    fillStyle: "",
    imageSmoothingEnabled: true,
  } as unknown as CanvasRenderingContext2D)
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(320)
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(320)
})

/** The images of the last frame drawn (one slice, then its heatmap when shown). */
function lastFrame(): string[] {
  const calls = ctx.drawImage.mock.calls
  const srcs = calls.map((c) => (c[0] as { src: string }).src)
  const lastSlice = srcs.map((s) => s.startsWith("slice:")).lastIndexOf(true)
  return srcs.slice(lastSlice)
}

describe("NoduleTable", () => {
  const nodules = job().nodules!

  it("selects a nodule by click or keyboard", () => {
    const onSelect = vi.fn()
    render(<NoduleTable nodules={nodules} selectable selected={1} onSelect={onSelect} />)
    const rows = screen.getAllByRole("row").slice(1)
    expect(rows[0]).toHaveAttribute("aria-selected", "true")
    fireEvent.click(rows[1])
    expect(onSelect).toHaveBeenLastCalledWith(2)
    fireEvent.keyDown(rows[1], { key: "Enter" })
    fireEvent.keyDown(rows[0], { key: " " })
    expect(onSelect.mock.calls).toEqual([[2], [2], [1]])
  })

  it("shows each probability with its percentage, and rows are plain without slices", () => {
    const onSelect = vi.fn()
    render(<NoduleTable nodules={nodules} selectable={false} selected={null} onSelect={onSelect} />)
    expect(screen.getByText("70.0%")).toBeInTheDocument()
    expect(screen.getByText("6.5 mm")).toBeInTheDocument()
    const row = screen.getAllByRole("row")[1]
    expect(row).not.toHaveAttribute("tabindex")
    fireEvent.click(row)
    expect(onSelect).not.toHaveBeenCalled()
  })
})

describe("CtJobView", () => {
  it("shows the steps and progress while running", async () => {
    vi.spyOn(api, "ctJob").mockResolvedValue(
      job({ status: "running", progress: 0.5, nodules: null, patient_ct_score: null })
    )
    withClient(<CtJobView jobId={JOB_ID} />)
    const steps = await screen.findByRole("list", { name: "Analysis steps" })
    expect(within(steps).getByText(/Preprocessing/)).toHaveTextContent("Preprocessing: done")
    expect(within(steps).getByText(/Lung segmentation/)).toHaveTextContent("not used")
    expect(within(steps).getByText(/Nodule scoring/)).toHaveTextContent("in progress")
    expect(screen.getByText("50%")).toBeInTheDocument()
    expect(screen.getByText(/does not segment the lungs/)).toBeInTheDocument()
    expect(screen.queryByText("Patient CT score")).not.toBeInTheDocument()
  })

  it("shows the failure", async () => {
    vi.spyOn(api, "ctJob").mockResolvedValue(
      job({ status: "failed", progress: 0.05, error: "The scan could not be read", nodules: null })
    )
    withClient(<CtJobView jobId={JOB_ID} />)
    expect(await screen.findByText("The scan could not be read")).toBeInTheDocument()
    expect(screen.getByText(/Preprocessing/)).toHaveTextContent("failed")
  })

  it("shows the score, the nodules and the selected nodule's slices when done", async () => {
    vi.spyOn(api, "ctJob").mockResolvedValue(job())
    const ctSlices = vi
      .spyOn(api, "ctSlices")
      .mockImplementation(async (_id, q) => slices(q.nodule, q.plane ?? "axial"))
    withClient(<CtJobView jobId={JOB_ID} />)
    expect(await screen.findByText("Patient CT score")).toBeInTheDocument()
    expect(screen.getAllByText("70.0%").length).toBeGreaterThan(0)
    expect(await screen.findByText("Nodule 1: slices and Grad-CAM")).toBeInTheDocument()
    // All three planes of the shown nodule are fetched at once.
    await waitFor(() => expect(ctSlices).toHaveBeenCalledTimes(3))
    fireEvent.click(screen.getAllByRole("row")[2])
    expect(await screen.findByText("Nodule 2: slices and Grad-CAM")).toBeInTheDocument()
    await waitFor(() =>
      expect(ctSlices.mock.calls.filter(([, q]) => q.nodule === 2)).toHaveLength(3)
    )
  })

  it("refuses an id that is not a job id without calling the API", () => {
    const ctJob = vi.spyOn(api, "ctJob")
    withClient(<CtJobView jobId="nope" />)
    expect(screen.getByText("That is not a CT job id")).toBeInTheDocument()
    expect(ctJob).not.toHaveBeenCalled()
  })
})

describe("SliceViewer", () => {
  beforeEach(() => {
    vi.spyOn(api, "ctSlices").mockImplementation(async (_id, q) =>
      slices(q.nodule, q.plane ?? "axial")
    )
  })

  it("draws the centre slice with its heatmap, and moves with the keys and wheel", async () => {
    withClient(<SliceViewer jobId={JOB_ID} nodule={1} />)
    const viewer = await screen.findByRole("group", { name: /Axial slice 3 of 5/ })
    await waitFor(() => expect(lastFrame()).toEqual(["slice:1axialc", "heat:1axialc"]))
    expect(screen.getByText(HEATMAP_CAPTION)).toBeInTheDocument()

    fireEvent.keyDown(viewer, { key: "ArrowUp" })
    await waitFor(() => expect(lastFrame()[0]).toBe("slice:1axiald"))
    fireEvent.keyDown(viewer, { key: "ArrowUp" })
    fireEvent.keyDown(viewer, { key: "ArrowUp" }) // stops at the last slice
    await waitFor(() => expect(lastFrame()[0]).toBe("slice:1axiale"))
    fireEvent.wheel(viewer, { deltaY: -100 })
    await waitFor(() => expect(lastFrame()[0]).toBe("slice:1axiald"))
    fireEvent.keyDown(viewer, { key: "Home" })
    await waitFor(() => expect(lastFrame()[0]).toBe("slice:1axialc"))
  })

  it("hides the heatmap and applies its opacity", async () => {
    withClient(<SliceViewer jobId={JOB_ID} nodule={1} />)
    await waitFor(() => expect(lastFrame()).toHaveLength(2))
    expect(ctx.alphas.at(-1)).toBeCloseTo(0.55) // default opacity, heatmap drawn last
    const toggle = screen.getByRole("switch", { name: "Grad-CAM heatmap" })
    expect(toggle).toHaveAttribute("aria-checked", "true")
    fireEvent.click(toggle)
    await waitFor(() => expect(lastFrame()).toEqual(["slice:1axialc"]))
    expect(toggle).toHaveAttribute("aria-checked", "false")
  })

  it("steps through slices with the buttons and pans only when zoomed", async () => {
    withClient(<SliceViewer jobId={JOB_ID} nodule={1} />)
    await waitFor(() => expect(lastFrame()[0]).toBe("slice:1axialc"))
    fireEvent.click(screen.getByRole("button", { name: "Next slice" }))
    await waitFor(() => expect(lastFrame()[0]).toBe("slice:1axiald"))
    fireEvent.click(screen.getByRole("button", { name: "Previous slice" }))
    fireEvent.click(screen.getByRole("button", { name: "Previous slice" }))
    await waitFor(() => expect(lastFrame()[0]).toBe("slice:1axialb"))

    const left = screen.getByRole("button", { name: "Move the view left" })
    expect(left).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Zoom in" }))
    expect(left).toBeEnabled()
    fireEvent.click(left)
    expect(screen.getByRole("button", { name: /Reset view/ })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Full screen viewer" })).toBeInTheDocument()
  })

  it("switches plane and zooms within its limits", async () => {
    withClient(<SliceViewer jobId={JOB_ID} nodule={1} />)
    await screen.findByRole("group", { name: /Axial slice/ })
    fireEvent.mouseDown(screen.getByRole("tab", { name: "Coronal" }), { button: 0 })
    await waitFor(() => expect(lastFrame()[0]).toBe("slice:1coronalc"))

    const zoomOut = screen.getByRole("button", { name: "Zoom out" })
    const zoomIn = screen.getByRole("button", { name: "Zoom in" })
    expect(zoomOut).toBeDisabled()
    for (let i = 0; i < 6; i++) fireEvent.click(zoomIn)
    expect(zoomIn).toBeDisabled()
    expect(screen.getByText(/zoom 4×/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: /Reset/ }))
    expect(screen.getByText(/zoom 1×/)).toBeInTheDocument()
  })
})
