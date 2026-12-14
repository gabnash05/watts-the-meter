import { useEffect, useRef, useState } from 'react'
import { message, type Heatmap } from './api'
import * as Slider from '@radix-ui/react-slider'
import { ChoiceField } from './Fields'
import type { Box, Size } from './domain'

const defaultHeatmapOpacity = 88
const heatmapLegend = 'linear-gradient(90deg, transparent, #ff3e1c, #ffe43c)'

function HeatmapOverlay({ map, opacity }: { map: Heatmap; opacity: number }) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const output = canvas.current?.getContext('2d')
    const samples = document.createElement('canvas')
    samples.width = map.columns
    samples.height = map.rows
    const input = samples.getContext('2d')
    if (!output || !input) return

    const pixels = input.createImageData(map.columns, map.rows)
    map.values.forEach((value, index) => {
      const strength = Math.sqrt(value)
      const color = [255, 62 + Math.round(166 * strength), 28 + Math.round(32 * strength)]
      pixels.data.set([...color, Math.round(strength * 255)], index * 4)
    })
    input.putImageData(pixels, 0, 0)

    const { width, height } = output.canvas
    output.clearRect(0, 0, width, height)
    output.imageSmoothingEnabled = true
    output.drawImage(samples, 0, 0, width, height)
  }, [map])

  return <canvas ref={canvas} width={map.columns * 32} height={map.rows * 32}
    className="explanation-overlay" style={{ opacity: opacity / 100 }} aria-hidden="true"/>
}

export function Explanation({ title, image, generate, disabled, digits, detection }: {
  title: string; image?: string | null; generate?: (signal: AbortSignal, position?: number) => Promise<Heatmap>
  disabled: boolean; digits?: string; detection?: { box: Box; size: Size }
}) {
  const request = useRef<AbortController>()
  const [map, setMap] = useState<Heatmap>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [target, setTarget] = useState('')
  const [opacity, setOpacity] = useState(defaultHeatmapOpacity)
  useEffect(() => () => request.current?.abort(), [])

  async function show(selected = target) {
    if (!generate || request.current) return
    const next = new AbortController()
    request.current = next
    setBusy(true); setError('')
    try {
      const result = await generate(next.signal, selected === '' ? undefined : Number(selected))
      if (!next.signal.aborted) setMap(result)
    } catch (problem) {
      if (!next.signal.aborted) setError(message(problem))
    } finally {
      request.current = undefined
      if (!next.signal.aborted) setBusy(false)
    }
  }

  return <section className="explanation stack" aria-label={title}>
    <header><h3>{title}</h3>
      {digits && <ChoiceField label="Heatmap target" compact value={target} disabled={busy || disabled}
        options={[{ value: '', label: 'Whole reading' }, ...Array.from(digits, (digit, index) => ({
          value: String(index), label: 'Digit ' + (index + 1) + ' (' + digit + ')',
        }))]} onChange={selected => {
          setTarget(selected)
          setMap(undefined)
          void show(selected)
        }}/>}
      {generate && image && <button className="btn" onClick={() => void show()} disabled={busy || disabled}>
        {busy ? 'Generating…' : map ? 'Regenerate' : 'Generate heatmap'}
      </button>}
    </header>
    {busy && <p className="help" role="status">Checking which regions affect the prediction…</p>}
    {error && <p className="help" role="alert">{error}</p>}
    {!generate && <p className="help">No matching prediction to explain.</p>}
    {map && image && <figure className="stack">
      <div className="explanation-image">
        <img src={image} alt={title + ' source image'}/>
        <HeatmapOverlay map={map} opacity={opacity}/>
        {detection && <svg className="detector-heatmap-box"
          viewBox={'0 0 ' + detection.size.join(' ')} preserveAspectRatio="none" aria-hidden="true">
          <rect x={detection.box[0]} y={detection.box[1]}
            width={detection.box[2] - detection.box[0]} height={detection.box[3] - detection.box[1]}/>
        </svg>}
      </div>
      <div className="heatmap-opacity">
        <span>Overlay opacity</span><span>{opacity}%</span>
        <Slider.Root className="heatmap-opacity-slider" min={0} max={100} step={1} value={[opacity]}
          onValueChange={([value]) => setOpacity(value)}>
          <Slider.Track className="heatmap-opacity-track"><Slider.Range className="heatmap-opacity-fill"/></Slider.Track>
          <Slider.Thumb className="heatmap-opacity-thumb" aria-label="Overlay opacity" aria-valuetext={opacity + '%'}/>
        </Slider.Root>
      </div>
      <figcaption className="explanation-legend help">
        <span>{map.method === 'gradient' ? 'Lower sensitivity' : 'Less impact'}</span>
        <i aria-hidden="true" style={{ background: heatmapLegend }}/>
        <span>{map.method === 'gradient' ? 'Higher sensitivity' : 'More impact'}</span>
      </figcaption>
    </figure>}
  </section>
}

export function PredictionConfidence({ digits, score, scores }: {
  digits: string; score?: number | null; scores?: number[] | null
}) {
  if (score == null) return null
  const percent = (value: number) => Math.round(value * 100) + '%'
  return <details className="prediction-confidence">
    <summary><span>Model confidence</span><strong>{percent(score)}</strong></summary>
    {scores?.length === digits.length
      ? <ul className="digit-scores" aria-label="Digit scores">
          {scores.map((value, index) => <li key={index} aria-label={'Digit ' + (index + 1) + ', ' + digits[index] + ', ' + percent(value)}>
            <b>{digits[index]}</b><small>{percent(value)}</small>
          </li>)}
        </ul>
      : <p className="help">Digit scores are unavailable for this reader.</p>}
  </details>
}
