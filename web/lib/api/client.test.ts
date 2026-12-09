import { describe, expect, it, vi } from "vitest"

import { API_URL, apiUrl, ApiError, fillPath, request, uploadWithProgress } from "./client"

function respond(status: number, body: unknown, contentType = "application/json") {
  const text = typeof body === "string" ? body : JSON.stringify(body)
  return vi
    .fn()
    .mockResolvedValue(new Response(text, { status, headers: { "Content-Type": contentType } }))
}

describe("fillPath and apiUrl", () => {
  it("fills and encodes path parameters", () => {
    expect(fillPath("/api/patients/{patient_id}", { patient_id: 7 })).toBe("/api/patients/7")
    expect(fillPath("/x/{id}", { id: "a b/c" })).toBe("/x/a%20b%2Fc")
  })
  it("rejects a missing parameter", () => {
    expect(() => fillPath("/x/{id}", {})).toThrow(/Missing path parameter "id"/)
  })
  it("adds only the query values that are set", () => {
    const url = new URL(
      apiUrl("/api/patients", undefined, { limit: 20, offset: 0, x: undefined, y: null, z: "" })
    )
    expect(url.origin + url.pathname).toBe(`${API_URL}/api/patients`)
    expect(Object.fromEntries(url.searchParams)).toEqual({ limit: "20", offset: "0" })
  })
})

describe("request", () => {
  it("returns the JSON body", async () => {
    const fetch = respond(200, { status: "ok" })
    vi.stubGlobal("fetch", fetch)
    await expect(request("/health")).resolves.toEqual({ status: "ok" })
    expect(fetch).toHaveBeenCalledWith(
      `${API_URL}/health`,
      expect.objectContaining({ method: "GET" })
    )
  })

  it("sends JSON bodies with their content type", async () => {
    const fetch = respond(200, {})
    vi.stubGlobal("fetch", fetch)
    const body = { patient: { code: "P-1" }, features: { a: 1 } }
    await request("/api/predict/clinical", { method: "POST", json: body })
    const init = fetch.mock.calls[0][1] as RequestInit
    expect(init.headers).toMatchObject({ "Content-Type": "application/json" })
    expect(JSON.parse(init.body as string)).toEqual(body)
  })

  it("turns the API's error body into an ApiError", async () => {
    vi.stubGlobal(
      "fetch",
      respond(422, {
        detail: "patient.code: must be a pseudonymous code",
        code: "validation_error",
        errors: ["patient.code: must be a pseudonymous code"],
        disclaimer: "…",
      })
    )
    const error = await request("/api/predict/clinical").catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({
      status: 422,
      code: "validation_error",
      detail: "patient.code: must be a pseudonymous code",
      errors: ["patient.code: must be a pseudonymous code"],
      isNetworkError: false,
    })
  })

  it("copes with an error that is not JSON", async () => {
    vi.stubGlobal("fetch", respond(502, "<html>Bad gateway</html>", "text/html"))
    const error = (await request("/health").catch((e: unknown) => e)) as ApiError
    expect(error.code).toBe("http_error")
    expect(error.status).toBe(502)
  })

  it("reports an unreachable API as a network error", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")))
    const error = (await request("/health").catch((e: unknown) => e)) as ApiError
    expect(error.isNetworkError).toBe(true)
    expect(error.code).toBe("network_error")
    expect(error.detail).toContain(API_URL)
  })
})

/** A stand-in XMLHttpRequest that the test drives by hand. */
class FakeXhr {
  static last: FakeXhr
  method = ""
  url = ""
  headers: Record<string, string> = {}
  body: unknown = null
  status = 0
  statusText = ""
  responseText = ""
  aborted = false
  upload: {
    onprogress: ((e: { lengthComputable: boolean; loaded: number; total: number }) => void) | null
  } = {
    onprogress: null,
  }
  onload: (() => void) | null = null
  onerror: (() => void) | null = null
  onabort: (() => void) | null = null
  constructor() {
    FakeXhr.last = this
  }
  open(method: string, url: string) {
    this.method = method
    this.url = url
  }
  setRequestHeader(name: string, value: string) {
    this.headers[name] = value
  }
  send(body: unknown) {
    this.body = body
  }
  abort() {
    this.aborted = true
    this.onabort?.()
  }
  respond(status: number, body: unknown) {
    this.status = status
    this.responseText = JSON.stringify(body)
    this.onload?.()
  }
}

describe("uploadWithProgress", () => {
  it("posts the form, reports progress and returns the JSON answer", async () => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr)
    const progress: number[] = []
    const form = new FormData()
    form.append("patient_code", "T-1")
    const pending = uploadWithProgress("/api/ct/upload", form, {
      onProgress: (f) => progress.push(f),
    })
    const xhr = FakeXhr.last
    expect(xhr.method).toBe("POST")
    expect(xhr.url).toBe(`${API_URL}/api/ct/upload`)
    expect(xhr.body).toBe(form)
    xhr.upload.onprogress?.({ lengthComputable: true, loaded: 25, total: 100 })
    xhr.upload.onprogress?.({ lengthComputable: false, loaded: 50, total: 0 }) // ignored
    xhr.respond(202, { job_id: "abc" })
    await expect(pending).resolves.toEqual({ job_id: "abc" })
    expect(progress).toEqual([0.25, 1])
  })

  it("turns the API's error body into an ApiError", async () => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr)
    const pending = uploadWithProgress("/api/ct/upload", new FormData())
    FakeXhr.last.respond(413, {
      detail: "Upload is larger than the limit of 2 MB",
      code: "http_error",
    })
    const error = await pending.catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({ status: 413, detail: "Upload is larger than the limit of 2 MB" })
  })

  it("reports a network failure as code network_error", async () => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr)
    const pending = uploadWithProgress("/api/ct/upload", new FormData())
    FakeXhr.last.onerror?.()
    await expect(pending).rejects.toMatchObject({ code: "network_error", status: 0 })
  })

  it("aborts with the signal", async () => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr)
    const controller = new AbortController()
    const pending = uploadWithProgress("/api/ct/upload", new FormData(), {
      signal: controller.signal,
    })
    controller.abort()
    await expect(pending).rejects.toMatchObject({ name: "AbortError" })
    expect(FakeXhr.last.aborted).toBe(true)
  })

  it("does not start when already aborted", async () => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr)
    const controller = new AbortController()
    controller.abort()
    FakeXhr.last = undefined as unknown as FakeXhr
    await expect(
      uploadWithProgress("/api/ct/upload", new FormData(), { signal: controller.signal })
    ).rejects.toMatchObject({ name: "AbortError" })
    expect(FakeXhr.last).toBeUndefined()
  })
})
