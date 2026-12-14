export const units = { electricity: 'kWh', water: 'm³' } as const
export type Utility = keyof typeof units
export const utilities = Object.keys(units) as Utility[]
export const names = { electricity: 'Electricity', water: 'Water' }
export type Box = [number, number, number, number]
export type Size = [number, number]
export type HeatmapStage = 'detector' | 'reader'
export type Result = {
  confidence?: number | null; digitScores?: number[] | null
  detectorModel?: string | null; readerModel?: string | null
  explainInputs?: Partial<Record<HeatmapStage, { image: Blob; box: Box }>>
  digits: string | null; photo: string; crop: string | null; box: Box | null; size: Size; photoId?: string }
export type TestPhoto = { id: string; utility: Utility; displayType?: 'lcd' | 'rolling' }
export type Settings = {
  phase: string; error?: string; samples: TestPhoto[]
  choices: Record<'detector' | 'reader', string[]>
  active: Partial<Record<'detector' | 'reader', string>>
  defaults: Partial<Record<'detector' | 'reader', string>>
}
export type Reading = { id: string; value: string; utility: Utility; date: string; house: string }
export type Billing = { closingDay: number; rate: string; currency?: Currency }
export type Cycle = { opening: string; start: string; end: string; rate: string }
export type House = { id: string; name: string; cycles: Partial<Record<Utility, Cycle>>; billing?: Partial<Record<Utility, Billing>> }
export type Data = { trackerVersion?: 1; scanDefaults?: { utility: Utility; house: string }; houses: House[]; readings: Reading[]; current: string }
const key = 'watts-meter-showcase-v1'

export function load(): Data {
  try {
    const data = JSON.parse(localStorage.getItem(key) ?? 'null') as Data | null
    if (data && Array.isArray(data.houses) && Array.isArray(data.readings)) {
      if (data.trackerVersion === 1) return data
      for (const house of data.houses) {
        for (const utility of utilities) {
          const cycle = house.cycles?.[utility]
          if (!cycle) continue
          if (validReading(cycle.opening) && Number.isFinite(day(cycle.start)) &&
              !data.readings.some(r => r.house === house.id && r.utility === utility && r.date === cycle.start)) {
            data.readings.push({ id: 'opening-' + house.id + utility, house: house.id, utility, date: cycle.start, value: cycle.opening })
          }
          if (!house.billing?.[utility] && Number.isFinite(day(cycle.end))) {
            house.billing = { ...house.billing, [utility]: { closingDay: Number(cycle.end.slice(-2)), rate: cycle.rate } }
          }
        }
      }
      return { ...data, trackerVersion: 1 }
    }
  } catch { /* Start with an empty browser store. */ }
  return { houses: [], readings: [], current: '' }
}

export function persist(data: Data) {
  localStorage.setItem(key, JSON.stringify(data))
}

export function today() {
  const now = new Date()
  return [now.getFullYear(), String(now.getMonth() + 1).padStart(2, '0'), String(now.getDate()).padStart(2, '0')].join('-')
}

export type ReadingDraft = { value: string; syntheticZero?: boolean }

export function splitReading({ value, syntheticZero }: ReadingDraft) {
  const digits = syntheticZero ? value.slice(2) : value.replace('.', '')
  const point = syntheticZero ? 0 : value.includes('.') ? value.indexOf('.') : digits.length
  return { digits, point }
}

export function formatReading(digits: string, point: number): ReadingDraft {
  if (point === 0 && digits) return { value: '0.' + digits, syntheticZero: true }
  return { value: digits.slice(0, point) + (point < digits.length ? '.' + digits.slice(point) : '') }
}

export const validReading = (value: string) => /^\d+(?:\.\d+)?$/.test(value) && value.replace(/^0\./, '').replace('.', '').length <= 16
export function day(value: string) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return NaN
  const ms = Date.parse(value + 'T00:00:00Z')
  return Number.isFinite(ms) && new Date(ms).toISOString().slice(0, 10) === value ? ms / 86400000 : NaN
}

export function validReadingDate(value: string) {
  return Number.isFinite(day(value)) && value <= today()
}

export function conflictingReading(candidate: Reading, readings: Reading[]) {
  if (!candidate.house) return
  const index = readings.findIndex(reading => reading.id === candidate.id)
  return readings.find((reading, position) => {
    if (reading.id === candidate.id || reading.house !== candidate.house || reading.utility !== candidate.utility) return false
    // On the same date, saved order breaks ties because readings carry no time of day.
    const earlier = reading.date < candidate.date ||
      (reading.date === candidate.date && (index < 0 || position < index))
    const amount = Number(candidate.value), existing = Number(reading.value)
    return earlier ? amount < existing : amount > existing
  })
}

export function readingOrderIssue(candidate: Reading, readings: Reading[]) {
  const conflict = conflictingReading(candidate, readings)
  if (conflict) {
    return 'The meter reading can’t go down. Check the date or value against ' +
      conflict.value + ' ' + units[candidate.utility] + ' on ' + conflict.date + '.'
  }
}

export function nextCycle(asOf: string, closingDay: number) {
  const now = new Date(asOf + 'T00:00:00Z')
  function boundary(offset: number) {
    const last = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() + offset + 1, 0))
    last.setUTCDate(Math.min(closingDay, last.getUTCDate()))
    return last.toISOString().slice(0, 10)
  }
  const offset = boundary(0) < asOf ? 1 : 0
  return { start: boundary(offset), end: boundary(offset + 1) }
}

function regressionRate(points: Reading[], cycleDays: number) {
  const first = points[0]
  if (first.utility !== 'electricity' || points.length < 8 || day(points[points.length - 1].date) - day(first.date) < 90) return

  const origin = day(first.date), opening = Number(first.value)
  let meanDay = 0, meanValue = 0, variance = 0, covariance = 0
  let previousDay = 0, previousValue = 0
  let baselineError = 0, regressionError = 0, checks = 0, wins = 0
  for (const [index, point] of points.entries()) {
    const elapsed = day(point.date) - origin
    const value = Number(point.value) - opening
    const horizon = elapsed - previousDay
    // Score a forecast before adding its target to the regression.
    if (index >= 4 && horizon >= cycleDays / 2 && horizon <= cycleDays * 1.5 && variance > 0) {
      const actual = value - previousValue
      const baseline = Math.abs(actual - previousValue / previousDay * horizon)
      const regression = Math.abs(actual - covariance / variance * horizon)
      baselineError += baseline
      regressionError += regression
      checks++
      if (regression < baseline) wins++
    }
    const deltaDay = elapsed - meanDay, deltaValue = value - meanValue
    meanDay += deltaDay / (index + 1)
    meanValue += deltaValue / (index + 1)
    variance += deltaDay * (elapsed - meanDay)
    covariance += deltaDay * (value - meanValue)
    previousDay = elapsed
    previousValue = value
  }
  if (checks < 3 || wins <= checks / 2 || baselineError === 0 || regressionError > baselineError * 0.95) return
  return covariance / variance
}

export function trackerEstimate(history: Reading[], billing: Billing | undefined, asOf = today()) {
  // Last entry for a date represents that day's closing register.
  const daily = new Map(history.map(reading => [reading.date, reading]))
  const points = [...daily.values()].sort((a, b) => a.date.localeCompare(b.date))
  const first = points[0], last = points.at(-1)
  if (!last || points.length < 2) return { points, hint: 'Add readings on two different dates to estimate usage.' }
  if (points.some((r, i) => i > 0 && Number(r.value) < Number(points[i-1].value))) {
    return { points, hint: 'A reading decreases. Check the entries for a correction or meter replacement.' }
  }
  const averageRate = (Number(last.value) - Number(first.value)) / (day(last.date) - day(first.date))
  if (!billing) return { points, dailyUse: averageRate, hint: 'Set your monthly closing day to see the next billing period.' }
  const { start, end } = nextCycle(asOf, billing.closingDay)
  const cycleDays = day(end) - day(start)
  const fittedRate = regressionRate(points, cycleDays)
  const dailyUse = fittedRate ?? averageRate
  const method = fittedRate === undefined ? 'average' : 'regression'
  return { points, dailyUse, projection: { start, end, usage: dailyUse * cycleDays, method } }
}

export const number = new Intl.NumberFormat('en-PH', { maximumFractionDigits: 2 })
export const currencies = [
  { value: 'PHP', label: 'Philippine peso (PHP)' },
  { value: 'USD', label: 'US dollar (USD)' },
  { value: 'EUR', label: 'Euro (EUR)' },
  { value: 'JPY', label: 'Japanese yen (JPY)' },
  { value: 'SGD', label: 'Singapore dollar (SGD)' },
] as const
export type Currency = typeof currencies[number]['value']
export const currencyFormatter = (currency: Currency = 'PHP') =>
  new Intl.NumberFormat('en-PH', { style: 'currency', currency })

const DAY_MS = 86400000
export function usageSeries(readings: Reading[], monthly: boolean) {
  const series: { date: string; value: number; days?: number }[] = []
  const months = new Map<string, { date: string; value: number; days: number }>()
  let total = 0
  readings.forEach((reading, index) => {
    const previous = readings[index - 1]
    const change = previous ? Number(reading.value) - Number(previous.value) : 0
    if (!monthly) {
      total += Math.max(0, change)
      series.push({ date: reading.date, value: total })
      return
    }
    if (!previous || change < 0) return
    const start = day(previous.date), end = day(reading.date)
    // Allocate each interval by elapsed days so sparse readings can span several months.
    for (let cursor = start; cursor < end;) {
      const date = new Date(cursor * DAY_MS)
      const month = date.toISOString().slice(0, 7) + '-01'
      date.setUTCDate(1)
      date.setUTCMonth(date.getUTCMonth() + 1)
      const boundary = Math.min(date.getTime() / DAY_MS, end)
      const bucket = months.get(month) ?? { date: month, value: 0, days: 0 }
      bucket.days += boundary - cursor
      bucket.value += change * (boundary - cursor) / (end - start)
      months.set(month, bucket)
      cursor = boundary
    }
  })
  return monthly ? [...months.values()] : series
}

const shortDate = new Intl.DateTimeFormat('en-PH', { month: 'short', day: 'numeric', timeZone: 'UTC' })
const monthDate = new Intl.DateTimeFormat('en-PH', { month: 'short', year: '2-digit', timeZone: 'UTC' })
export const dateLabel = (value: string, monthly: boolean) =>
  (monthly ? monthDate : shortDate).format(day(value) * DAY_MS)

export function initialBox({ box, size: [w, h] }: Result): Box {
  return box ?? [Math.floor(w / 4), Math.floor(h / 4), Math.ceil(w * 3 / 4), Math.ceil(h * 3 / 4)]
}
