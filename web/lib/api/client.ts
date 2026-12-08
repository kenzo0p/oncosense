/**
 * A small typed client for the lungrisk API (`api/` in the repository).
 *
 * Types come from `schema.ts`, generated from the API's OpenAPI document with
 * `npm run gen:api` (regenerate it after changing the API). Every error is thrown as
 * an `ApiError` carrying the API's `{detail, code, errors}` body, or code
 * `network_error` when the API cannot be reached.
 *
 * Never log request bodies, files or file names here: they are patient data.
 */
import type { components, paths } from "./schema"

export type Schemas = components["schemas"]
export type ApiPath = keyof paths

const DEFAULT_API_URL = "http://localhost:8000"

/** The API base URL, from `NEXT_PUBLIC_API_URL` (inlined at build time). */
export const API_URL = (process.env.NEXT_PUBLIC_API_URL || DEFAULT_API_URL).replace(/\/+$/, "")

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly detail: string
  readonly errors: string[]

  constructor(status: number, code: string, detail: string, errors: string[] = []) {
    super(detail)
    this.name = "ApiError"
    this.status = status
    this.code = code
    this.detail = detail
    this.errors = errors
  }

  /** The API could not be reached at all (not running, wrong URL, CORS). */
  get isNetworkError(): boolean {
    return this.status === 0
  }
}

export function isApiError(error: unknown): error is ApiError {
  return error instanceof ApiError
}

type QueryValue = string | number | boolean | null | undefined

export interface RequestOptions {
  method?: "GET" | "POST"
  /** Values for `{name}` placeholders in the path. */
  params?: Record<string, string | number>
  query?: Record<string, QueryValue>
  /** Sent as JSON. */
  json?: unknown
  /** Sent as multipart/form-data (file uploads). */
  form?: FormData
  signal?: AbortSignal
}

/** `path` with its `{name}` placeholders filled from `params`, each URL-encoded. */
export function fillPath(path: string, params: Record<string, string | number> = {}): string {
  return path.replace(/\{([^}]+)\}/g, (_, name: string) => {
    const value = params[name]
    if (value === undefined) throw new Error(`Missing path parameter "${name}" for ${path}`)
    return encodeURIComponent(String(value))
  })
}

/** The full URL of an API path, with the query values that are set. */
export function apiUrl(
  path: string,
  params?: Record<string, string | number>,
  query: Record<string, QueryValue> = {}
): string {
  const url = new URL(API_URL + fillPath(path, params))
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== "")
      url.searchParams.set(key, String(value))
  }
  return url.toString()
}

function asStrings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : []
}

/** An `ApiError` from a failed response: the API's own body when it has one. */
export async function errorFromResponse(response: Response): Promise<ApiError> {
  let body: unknown = null
  try {
    body = await response.json()
  } catch {
    // not JSON (e.g. a proxy's HTML error page)
  }
  return errorFromBody(response.status, response.statusText, body)
}

/** An `ApiError` from a failed response's status and parsed body (`null` if not JSON). */
export function errorFromBody(status: number, statusText: string, body: unknown): ApiError {
  if (body && typeof body === "object") {
    const { detail, code, errors } = body as Record<string, unknown>
    if (typeof detail === "string") {
      return new ApiError(
        status,
        typeof code === "string" ? code : "http_error",
        detail,
        asStrings(errors)
      )
    }
  }
  const text = statusText || "Request failed"
  return new ApiError(status, "http_error", `${text} (HTTP ${status})`)
}

/** Fetch `path` and return its JSON body as `T`; throw an `ApiError` otherwise. */
export async function request<T>(path: ApiPath, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", params, query, json, form, signal } = options
  const headers: Record<string, string> = { Accept: "application/json" }
  let body: BodyInit | undefined
  if (form !== undefined) {
    body = form
  } else if (json !== undefined) {
    headers["Content-Type"] = "application/json"
    body = JSON.stringify(json)
  }

  let response: Response
  try {
    response = await fetch(apiUrl(path, params, query), { method, headers, body, signal })
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error
    throw networkError()
  }
  if (!response.ok) throw await errorFromResponse(response)
  return (await response.json()) as T
}

function networkError(): ApiError {
  return new ApiError(
    0,
    "network_error",
    `Cannot reach the API at ${API_URL}. Is it running (make api) and does it allow this origin (LUNGRISK_CORS_ORIGINS)?`
  )
}

export interface UploadOptions {
  params?: Record<string, string | number>
  /** Called with the fraction of the body sent so far (0 to 1). */
  onProgress?: (fraction: number) => void
  signal?: AbortSignal
}

/**
 * POST `form` to `path` as multipart/form-data, reporting upload progress (which
 * `fetch` cannot), and return the JSON answer as `T`. Errors are `ApiError`s as from
 * `request`; an abort rejects with an `AbortError` DOMException.
 */
export function uploadWithProgress<T>(
  path: ApiPath,
  form: FormData,
  { params, onProgress, signal }: UploadOptions = {}
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("The upload was cancelled", "AbortError"))
      return
    }
    const xhr = new XMLHttpRequest()
    const onAbort = () => xhr.abort()
    xhr.open("POST", apiUrl(path, params))
    xhr.setRequestHeader("Accept", "application/json")
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) onProgress?.(event.loaded / event.total)
    }
    xhr.onload = () => {
      signal?.removeEventListener("abort", onAbort)
      let body: unknown = null
      try {
        body = xhr.responseText ? JSON.parse(xhr.responseText) : null
      } catch {
        // not JSON
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress?.(1)
        resolve(body as T)
      } else {
        reject(errorFromBody(xhr.status, xhr.statusText, body))
      }
    }
    xhr.onerror = () => {
      signal?.removeEventListener("abort", onAbort)
      reject(networkError())
    }
    xhr.onabort = () => {
      signal?.removeEventListener("abort", onAbort)
      reject(new DOMException("The upload was cancelled", "AbortError"))
    }
    signal?.addEventListener("abort", onAbort)
    xhr.send(form)
  })
}
