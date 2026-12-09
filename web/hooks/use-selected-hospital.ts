import { useCallback, useSyncExternalStore } from "react"

import { findHospital, type Hospital } from "@/lib/hospitals"

const KEY = "oncosense.hospital"
const EVENT = "oncosense:hospital"

function subscribe(onChange: () => void) {
  window.addEventListener("storage", onChange)
  window.addEventListener(EVENT, onChange)
  return () => {
    window.removeEventListener("storage", onChange)
    window.removeEventListener(EVENT, onChange)
  }
}

function read(): string | null {
  try {
    return window.localStorage.getItem(KEY)
  } catch {
    return null // storage blocked
  }
}

/** The hospital chosen on the sign-in screen (branding only), kept in this browser. */
export function useSelectedHospital(): [Hospital | null, (id: string | null) => void] {
  const id = useSyncExternalStore(subscribe, read, () => null)
  const select = useCallback((next: string | null) => {
    try {
      if (next === null) window.localStorage.removeItem(KEY)
      else window.localStorage.setItem(KEY, next)
    } catch {
      // storage blocked: the choice lasts until the page closes
    }
    window.dispatchEvent(new Event(EVENT))
  }, [])
  return [findHospital(id), select]
}
