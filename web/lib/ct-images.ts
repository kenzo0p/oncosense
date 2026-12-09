/**
 * Decoded slice images for the canvas viewer, cached per job, nodule and plane, so a
 * plane or nodule seen before is drawn at once. TanStack Query keeps the API's base64
 * answer (`ctSlicesQuery`); this keeps the decoded images. Browser only.
 */
import type { Plane, Slices } from "@/lib/api/endpoints"
import { LruCache } from "@/lib/ct-job"

export interface DecodedStack {
  slices: HTMLImageElement[]
  heatmaps: HTMLImageElement[]
}

// Each stack is a few dozen small PNGs; 3 planes x 8 nodules fit easily.
const cache = new LruCache<string, Promise<DecodedStack>>(24)

export function stackKey(jobId: string, nodule: number, plane: Plane): string {
  return `${jobId}/${nodule}/${plane}`
}

function loadPng(base64: string): Promise<HTMLImageElement> {
  const img = new Image()
  img.src = `data:image/png;base64,${base64}`
  if (typeof img.decode === "function") return img.decode().then(() => img)
  return new Promise((resolve, reject) => {
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error("A slice image could not be decoded"))
  })
}

/** The decoded images of one stack (from the cache when already decoded). */
export function decodeStack(
  jobId: string,
  nodule: number,
  plane: Plane,
  data: Pick<Slices, "slices" | "heatmaps">
): Promise<DecodedStack> {
  const key = stackKey(jobId, nodule, plane)
  const cached = cache.get(key)
  if (cached) return cached
  const pending = Promise.all([
    Promise.all(data.slices.map(loadPng)),
    Promise.all(data.heatmaps.map(loadPng)),
  ]).then(([slices, heatmaps]) => ({ slices, heatmaps }))
  cache.set(key, pending)
  // A failed decode is not kept: the next call tries again.
  pending.catch(() => {
    if (cache.peek(key) === pending) cache.delete(key)
  })
  return pending
}
