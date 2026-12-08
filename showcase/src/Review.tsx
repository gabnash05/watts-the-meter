import { ChoiceField, DateField } from './Fields'
import type { ReactNode } from 'react'
import { DigitEditor } from './DigitEditor'
import { names, units, validReading, validReadingDate, type House, type Result, type Utility } from './domain'
import { Notice, UtilitySwitch } from './ui'

type Props = {
  result: Result; utility: Utility; value: string; house: string; houses: House[]
  date: string; onDate: (date: string) => void
  busy: string
  onUtility: (utility: Utility) => void; onValue: (value: string) => void; onHouse: (id: string) => void
  editor: ReactNode; onRetake: () => void; onSave: () => void
}

export function Review(props: Props) {
  const { result, value, utility, house, houses, busy } = props
  return <div className="review-flow stack">
      <UtilitySwitch value={utility} onChange={props.onUtility} disabled={!!busy} />
      <section className="register inset stack" aria-label="Reading card">
      <DigitEditor value={value} unit={units[utility]} disabled={!!busy} change={props.onValue}/>
      {busy && <div className="notice-overlay"><Notice>{busy}</Notice></div>}
      {!busy && !result.digits && !value && <p className="help">Digits unclear. Enter the reading or retake the photo.</p>}
      <figure className="reading-preview">
        {result.crop ? <img src={result.crop} alt="Meter reading used for the prediction" /> : <span className="help">No reading crop yet</span>}
      </figure>
      <div className="review-save">
        <DateField label="Reading date" value={props.date} onChange={props.onDate}/>
        <ChoiceField label="Save to" value={house} disabled={!!busy} onChange={props.onHouse}
          options={[...houses.map(item => ({ value: item.id, label: item.name })),
            { value: '', label: 'Save unlinked' }, { value: 'new', label: 'Add a house…' }]}/>
      </div>
      {!validReadingDate(props.date) && <p className="help">Choose today or an earlier date.</p>}
      <button className="btn primary full" disabled={!!busy || !validReading(value) || !validReadingDate(props.date)} onClick={props.onSave}>Save reading</button>
      </section>
      {props.editor}
      <button className="btn self-start" disabled={!!busy} onClick={props.onRetake}>Retake photo</button>
  </div>
}

export function ChangeUtility({ utility, onConfirm, onCancel }: {
  utility: Utility; onConfirm: () => void; onCancel: () => void
}) {
  return <div className="stack">
    <p>Switching meter type will reread the photo and replace your edit.</p>
    <button className="btn primary" onClick={onConfirm}>Switch to {names[utility].toLowerCase()}</button>
    <button className="text-button" onClick={onCancel}>Keep editing</button>
  </div>
}
