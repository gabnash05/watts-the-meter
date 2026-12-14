import { ChoiceField, DateField } from './Fields'
import { useState, type ReactNode } from 'react'
import { Explanation, PredictionConfidence } from './Explanation'
import { DigitEditor } from './DigitEditor'
import { names, units, validReading, validReadingDate, type House, type ReadingDraft, type Result, type Utility } from './domain'
import { Notice, Sheet, UtilitySwitch } from './ui'
import { explainPrediction, type Source } from './api'

type Props = {
  result: Result; utility: Utility; reading: ReadingDraft; house: string; houses: House[]
  date: string; onDate: (date: string) => void
  busy: string
  digitsChanged: boolean
  explain: boolean
  source: Source
  detectorResult?: Result
  modelSelection: string
  predictionRevision: number
  detectorRevision: number
  dateSource: 'photo' | 'today' | 'manual'
  onResetDigits: () => void
  saveIssue?: string
  onSaveIssueNavigate?: () => void
  onUtility: (utility: Utility) => void; onValue: (reading: ReadingDraft) => void; onHouse: (id: string) => void
  editor: ReactNode; onRetake: () => void; onSave: () => void
}

export function Review(props: Props) {
  const { result, reading, utility, house, houses, busy } = props
  const { value } = reading
  const detector = props.detectorResult
  const [previewOpen, setPreviewOpen] = useState(false)
  const origin = { photo: 'From photo capture date', today: 'Today · capture date unavailable', manual: 'Manually chosen' }[props.dateSource]
  function jump(id: string) {
    const target = document.getElementById(id)
    target?.scrollIntoView({ block: 'start' })
    target?.focus({ preventScroll: true })
  }

  return <div className={props.explain ? "review-flow review-with-dev stack" : "review-flow stack"}>
      <UtilitySwitch value={utility} onChange={props.onUtility} disabled={!!busy} />
      <div className="review-dev-row">
      <section className="register inset stack" id="reading-card" tabIndex={-1} aria-label="Reading card">
      <DigitEditor revision={props.predictionRevision} reading={reading} unit={units[utility]} disabled={!!busy} change={props.onValue}/>
      {busy && <div className="notice-overlay reading-progress"><Notice>{busy}</Notice></div>}
      {!busy && !result.digits && !value && <p className="help">Digits unclear. Enter the reading or retake the photo.</p>}
      {props.digitsChanged && result.digits && <button className="text-button self-start"
        disabled={!!busy} onClick={props.onResetDigits}>Reset digits</button>}
      <button className="reading-preview preview-button" type="button" disabled={!result.crop} aria-label="Expand crop preview"
        onClick={() => setPreviewOpen(true)}>
        {result.crop ? <img key={props.predictionRevision} src={result.crop} alt="Meter reading used for the prediction"/> : <span className="help">No reading crop yet</span>}
      </button>
      <button className="text-button self-start" onClick={() => jump('adjust-register')}>Adjust crop ↓</button>
      <div className={"review-save" + (props.saveIssue ? " review-conflict" : "")}>
        <div className="stack review-date-field">
          <DateField label="Reading date" value={props.date} onChange={props.onDate}/>
          <small className="help">{origin}</small>
        </div>
        <ChoiceField label="Location" value={house} disabled={!!busy} onChange={props.onHouse}
          options={[...houses.map(item => ({ value: item.id, label: item.name })),
            { value: '', label: 'Save unlinked' }, { value: 'new', label: 'Add a house…' }]}/>
      </div>
      {!validReadingDate(props.date) && <p className="help">Choose today or an earlier date.</p>}
      {props.saveIssue && <Notice error>{props.saveIssue}{props.onSaveIssueNavigate &&
        <button className="text-button" onClick={props.onSaveIssueNavigate}>View conflicting record</button>}</Notice>}
      <button className="btn primary full" disabled={!!busy || !validReading(value) || !validReadingDate(props.date)} onClick={props.onSave}>Save reading</button>
      </section>
      {props.explain && <aside className="dev-panel stack" aria-label="Dev mode reader tools">
        <span className="dev-label">Dev mode</span>
        {!props.digitsChanged && result.digits && <PredictionConfidence digits={result.digits}
          score={result.confidence} scores={result.digitScores}/>}
        <Explanation key={props.modelSelection + props.predictionRevision}
          title="Reader heatmap" image={result.crop} disabled={!!busy}
          digits={result.digitScores?.length === result.digits?.length ? result.digits ?? undefined : undefined}
          generate={result.digits && result.readerModel
            ? (signal, position) => explainPrediction(props.source, utility, 'reader', result, signal, position) : undefined}/>
      </aside>}
      </div>
      <div className="review-dev-row">
      <section className="stack review-crop-section" id="adjust-register" tabIndex={-1} aria-label="Adjust register crop">
        <button className="text-button self-start" onClick={() => jump('reading-card')}>↑ Back to reading</button>
        {props.editor}
      </section>
      {props.explain && <aside className="dev-panel stack" aria-label="Dev mode detector tools">
        <span className="dev-label">Dev mode</span>
        <Explanation key={props.modelSelection + props.detectorRevision}
          title="Detector heatmap" image={detector?.photo} disabled={!!busy}
          detection={detector?.box ? { box: detector.box, size: detector.size } : undefined}
          generate={detector?.detectorModel
            ? signal => explainPrediction(props.source, utility, 'detector', detector, signal) : undefined}/>
      </aside>}
      </div>
      {previewOpen && result.crop && <Sheet title="Register preview" onClose={() => setPreviewOpen(false)}>
        <img className="expanded-reading" src={result.crop} alt="Enlarged meter reading"/>
      </Sheet>}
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
