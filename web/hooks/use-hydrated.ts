import { useSyncExternalStore } from "react"

const subscribe = () => () => {}

/**
 * `false` on the server and while hydrating, `true` after. For data the shell may
 * already have fetched when a page segment hydrates (with streamed rendering it
 * hydrates later): render the server's fallback until then, so the HTML matches.
 */
export function useHydrated(): boolean {
  return useSyncExternalStore(
    subscribe,
    () => true,
    () => false
  )
}
