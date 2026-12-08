/** Formatting of probabilities, metrics, dates and names for display. */

/** A probability in [0, 1] as a percentage: `0.1234` → `"12.3%"`; `null` → `"—"`. */
export function formatPercent(p: number | null | undefined, digits = 1): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return "—"
  const pct = p * 100
  const smallest = 10 ** -digits
  if (pct > 0 && pct < smallest) return `<${smallest.toFixed(digits)}%`
  if (pct < 100 && pct > 100 - smallest) return `>${(100 - smallest).toFixed(digits)}%`
  return `${pct.toFixed(digits)}%`
}

/** A metric such as an AUC or Brier score: `0.83657` → `"0.837"`; `null` → `"—"`. */
export function formatMetric(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—"
  return x.toFixed(digits)
}

/** A signed number, always with its sign: `0.42` → `"+0.42"`, `-0.1` → `"−0.10"`. */
export function formatSigned(x: number, digits = 2): string {
  const text = Math.abs(x).toFixed(digits)
  if (Number(text) === 0) return text
  return x > 0 ? `+${text}` : `−${text}`
}

const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" })
const dateTimeFormat = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "short",
})

function toDate(value: string | null | undefined): Date | null {
  if (!value) return null
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? null : date
}

export function formatDate(value: string | null | undefined): string {
  const date = toDate(value)
  return date ? dateFormat.format(date) : "—"
}

export function formatDateTime(value: string | null | undefined): string {
  const date = toDate(value)
  return date ? dateTimeFormat.format(date) : "—"
}

/** A short date for chart axes, e.g. `"21 Sep"`, from `YYYY-MM-DD`. */
export function formatWeek(isoDate: string): string {
  const date = toDate(`${isoDate}T00:00:00`)
  return date ? date.toLocaleDateString(undefined, { day: "numeric", month: "short" }) : isoDate
}

/** A model feature or setting name for people: `"pack_years"` → `"Pack years"`. */
export function humanize(name: string): string {
  const words = name.replace(/[_-]+/g, " ").trim()
  return words ? words[0].toUpperCase() + words.slice(1) : name
}

/** `"female"` → `"Female"`; anything else as it is; missing → `"—"`. */
export function formatSex(sex: string | null | undefined): string {
  if (!sex) return "—"
  return sex === "female" || sex === "male" ? humanize(sex) : sex
}
