import { useLayoutEffect, useRef, useState, type SyntheticEvent } from 'react'
import * as Slider from '@radix-ui/react-slider'
import { formatReading, splitReading, validReading, type ReadingDraft } from './domain'

export function DigitEditor({ revision, reading, unit, disabled, change }: {
  revision: number
  reading: ReadingDraft; unit: string; disabled: boolean; change: (reading: ReadingDraft) => void
}) {
  const { value, syntheticZero } = reading
  const input = useRef<HTMLInputElement>(null)
  const [selection, setSelection] = useState<{ start: number; end: number }>()
  const wheels = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (!selection || document.activeElement !== input.current) return
    const row = wheels.current
    const wheel = row?.querySelector<HTMLElement>('[data-selected], [data-caret]')
    if (!row || !wheel) return
    const bounds = row.getBoundingClientRect(), target = wheel.getBoundingClientRect()
    if (target.left < bounds.left) row.scrollLeft -= bounds.left - target.left + 4
    else if (target.right > bounds.right) row.scrollLeft += target.right - bounds.right + 4
  }, [selection, value])
  function trackSelection(event: SyntheticEvent<HTMLInputElement>) {
    const { selectionStart, selectionEnd } = event.currentTarget
    setSelection({ start: selectionStart ?? 0, end: selectionEnd ?? 0 })
  }

  function selectDigit(index: number) {
    const field = input.current
    if (!field) return
    field.focus({ preventScroll: true })
    field.setSelectionRange(index, index + 1)
    setSelection({ start: index, end: index + 1 })
  }
  const { digits, point: split } = splitReading(reading)
  const min = 0, max = digits.length
  function step(i: number, by: number) {
    const digit = (Number(digits[i]) + by + 10) % 10
    change(formatReading(digits.slice(0, i) + digit + digits.slice(i + 1), split))
  }
  const usable = validReading(value)
  return <div className="digit-editor">
    <header><h2>Reading</h2><span className="unit">{unit}</span></header>
    <input ref={input} className={usable ? 'wheel-input' : 'wheel-empty-input'} aria-label="Reading digits"
      placeholder="Enter reading" inputMode="decimal" value={value} maxLength={18} disabled={disabled}
      aria-invalid={!!value && !usable} onSelect={trackSelection} onFocus={trackSelection}
      onBlur={() => setSelection(undefined)} onChange={event => {
        const next = event.target.value.replace(',', '.')
        if (!/^\d*(?:\.\d*)?$/.test(next)) return
        trackSelection(event)
        change({ value: next, syntheticZero: syntheticZero && next.startsWith('0.') })
      }}/>
    {usable && <>
      <div className="drums" ref={wheels} aria-label="Adjust individual digits">
        {split === 0 && <span className="prefix-decimal">0<span>.</span></span>}
        {Array.from(digits, (digit, i) => {
          const index = i + (syntheticZero ? 2 : Number(i >= split))
          const selected = selection && index >= selection.start && index < selection.end
          const caret = selection?.start === selection?.end ? selection?.start : undefined
          const caretSide = caret === index ? 'before' : i === digits.length - 1 && caret === index + 1 ? 'after' : undefined
          return <div className="drum" key={i}>
          <button aria-label={'Increase digit ' + (i+1)} disabled={disabled} onClick={() => step(i,1)}>▴</button>
          <button className={i >= split ? 'drum-face fractional' : 'drum-face'} type="button"
            aria-label={'Edit digit ' + (i + 1) + ', ' + digit} disabled={disabled}
            data-selected={selected || undefined} data-caret={caretSide} onClick={() => selectDigit(index)}>
            <b key={revision} className="rolling-digit" style={{ animationDelay: Math.min(i, 7) * 11 + 'ms' }}><span key={digit}>{digit}</span></b>{i + 1 === split && split < digits.length && <i>.</i>}
          </button>
          <button aria-label={'Decrease digit ' + (i+1)} disabled={disabled} onClick={() => step(i,-1)}>▾</button>
        </div>})}
      </div>
      <div className="scale-label">Decimal point</div>
      {max > min && <Slider.Root className="decimal-slider" min={min} max={max} step={1}
        disabled={disabled} value={[split]} onValueChange={([n]) => change(formatReading(digits, n))}>
        <Slider.Track className="scale-track"><Slider.Range /></Slider.Track>
        <Slider.Thumb className="scale-thumb" aria-label="Decimal point position" aria-valuetext={value}/>
      </Slider.Root>}
    </>}
  </div>
}
