import type { Box, HeatmapStage, Result, Settings, TestPhoto, Utility } from './domain'

import { validReadingDate } from './domain'

export async function photoCaptureDate(file: File): Promise<string | undefined> {
  try {
    const { load } = await import('exifreader')
    const tags = await load(file, { expanded: true, includeTags: { exif: ['DateTimeOriginal'] } })
    const stamp = tags.exif?.DateTimeOriginal?.value[0] ?? ''
    const match = /^(\d{4}):(\d{2}):(\d{2}) /.exec(stamp)
    const date = match?.slice(1).join('-')
    if (date && validReadingDate(date)) return date
  } catch { /* Photos without readable metadata can still be scanned. */ }
  return undefined
}

export type Source = { file: File; preview?: string } | { sample: string }

class ApiError extends Error {
  constructor(message: string, public status: number) { super(message) }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch (error) {
    if (error instanceof TypeError) throw new ApiError('Connection lost. Try again.', 0)
    throw error
  }
  const data = await response.json()
  if (!response.ok) throw new ApiError(data.error || 'Try again.', response.status)
  return data as T
}

type SettingsResponse = Omit<Settings, 'samples'> & {
  samples: (string | TestPhoto)[]
  sampleUtilities?: Partial<Record<string, Utility>>
  sampleDisplayTypes?: Partial<Record<string, TestPhoto['displayType']>>
}

export async function getSettings(): Promise<Settings> {
  const settings = await api<SettingsResponse>('/api/settings')
  const samples = settings.samples.map(sample => typeof sample === 'string'
    ? { id: sample, utility: settings.sampleUtilities?.[sample] ?? 'water' as const,
        displayType: settings.sampleDisplayTypes?.[sample] }
    : sample)
  return { ...settings, samples }
}

function encodeRegion(image: ImageBitmap, box: Box, width: number, height: number, type: string) {
  const started = performance.now()
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d')
  if (!context) throw new Error('Canvas unavailable.')
  context.drawImage(image, box[0], box[1], box[2] - box[0], box[3] - box[1], 0, 0, width, height)
  return new Promise<Blob>((resolve, reject) => canvas.toBlob(
    blob => {
      performance.measure('meter-encode-region', { start: started })
      if (blob) resolve(blob)
      else reject(new Error('Image encoding failed.'))
    }, type, 0.92))
}

// Opt in while comparing the two transports on the target phone.
async function readRegions(file: File, photo: string, utility: Utility, manual?: Box): Promise<Result> {
  const image = await createImageBitmap(file, { imageOrientation: 'from-image' })
  try {
    const { width, height } = image
    if (width * height > 50000000) throw new Error('Photo too large.')
    let box = manual ?? null
    let detectorModel: string | null | undefined
    const explainInputs: NonNullable<Result["explainInputs"]> = {}
    if (!box) {
      const ratio = Math.min(1, 1600 / Math.max(width, height))
      const frame = await encodeRegion(image, [0, 0, width, height],
        Math.max(1, Math.round(width * ratio)), Math.max(1, Math.round(height * ratio)), 'image/jpeg')
      const detection = await api<Pick<Result, 'size' | 'box' | 'detectorModel'>>('/api/detect?utility=' + utility, { method: 'POST', body: frame })
      if (detection.box) {
        detectorModel = detection.detectorModel
        explainInputs.detector = { image: frame, box: detection.box }
        const [left, top, right, bottom] = detection.box
        const [w, h] = detection.size
        box = [Math.floor(left * width / w), Math.floor(top * height / h),
          Math.ceil(right * width / w), Math.ceil(bottom * height / h)]
      }
    }
    if (!box) return { photo, size: [width, height], box, digits: null, crop: null }
    const crop = await encodeRegion(image, box, box[2] - box[0], box[3] - box[1], 'image/png')
    if (crop.size > 20 * 1024 * 1024) throw new Error('Crop exceeds upload limit.')
    const reading = await api<Pick<Result, 'digits' | 'crop' | 'confidence' | 'digitScores' | 'readerModel'>>('/api/recognize', { method: 'POST', body: crop })
    explainInputs.reader = { image: crop, box: [0, 0, box[2] - box[0], box[3] - box[1]] }
    return { ...reading, photo, size: [width, height], box, detectorModel, explainInputs }
  } finally {
    image.close()
  }
}

export async function readPhoto(source: Source, utility: Utility, box?: Box, photoId?: string) {
  const query = new URLSearchParams({ utility })
  if ('file' in source && source.preview) {
    query.set('preview', 'local')
    if (new URLSearchParams(location.search).get('upload') === 'split') {
      try {
        return await readRegions(source.file, source.preview, utility, box)
      } catch (error) {
        if (error instanceof ApiError && error.status !== 404) throw error
        // Let the server decode the original and provide a browser-compatible preview.
        query.delete('preview')
      }
    }
  }
  if (box) query.set('crop', box.join(','))
  const path = 'file' in source ? '/api/read' : '/api/sample/' + encodeURIComponent(source.sample)
  if (photoId && 'file' in source) {
    query.set('photo', photoId)
    try {
      return await api<Result>(path + '?' + query, { method: 'POST' })
    } catch (error) {
      if (!(error instanceof ApiError) || error.status !== 410) throw error
      query.delete('photo')
    }
  }
  return api<Result>(path + '?' + query, { method: 'POST', body: 'file' in source ? source.file : null })
}

export function readLiveFrame(file: File, utility: Utility, signal: AbortSignal) {
  const query = new URLSearchParams({ utility, preview: 'live', cropPreview: '0' })
  return api<Result>('/api/read?' + query, { method: 'POST', body: file, signal })
}

export type Heatmap = { columns: number; rows: number; values: number[]; method: 'gradient' | 'occlusion' }

export function explainPrediction(source: Source, utility: Utility, stage: HeatmapStage, result: Result, signal: AbortSignal, position?: number) {
  const input = result.explainInputs?.[stage]
  const box = input?.box ?? result.box
  const model = stage === 'detector' ? result.detectorModel : result.readerModel
  if (!box || !model) throw new Error('A matching prediction is required.')
  const query = new URLSearchParams({ stage, utility, crop: box.join(','), model })
  if (stage === 'reader' && result.digits) query.set('digits', result.digits)
  if (position !== undefined) query.set('position', String(position))
  if (!input && 'sample' in source) query.set('sample', source.sample)
  const body = input?.image ?? ('file' in source ? source.file : undefined)
  return api<Heatmap>('/api/explain?' + query, { method: 'POST', body, signal })
}

export const message = (error: unknown) => error instanceof ApiError ? error.message : 'Connection lost. Try again.'
