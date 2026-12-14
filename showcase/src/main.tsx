import { ChoiceField } from './Fields'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { api, getSettings, message, photoCaptureDate, readPhoto, type Source } from './api'
import { conflictingReading, formatReading, load, persist, readingOrderIssue, splitReading, today, validReading, validReadingDate, type Billing, type Data, type Reading, type ReadingDraft, type Result, type Settings, type Utility } from './domain'
import { Scan } from './Scan'
import { Landing } from './Landing'
import { ChangeUtility, Review } from './Review'
import { Forecast } from './Forecast'
import { CropEditor } from './CropEditor'
import { Icon, Notice, Sheet } from './ui'
import './tokens.css'
import './components.css'
import './app.css'
import './instrument.css'
import './motion.css'

type Screen = 'home' | 'scan' | 'review' | 'forecast'
const routes: Screen[] = ['scan', 'review', 'forecast']
const titles = { scan: 'Scan Meter', review: 'Review reading', forecast: 'Bill forecast' }
function route(): Screen {
  const value = location.hash.slice(1)
  if (!value) return 'home'
  return routes.includes(value as Screen) ? value as Screen : 'scan'
}
const id = () => Array.from(crypto.getRandomValues(new Uint32Array(4)), word => word.toString(16).padStart(8, '0')).join('')

function App() {
  const [data, setData] = useState(load)
  const [screen, setScreen] = useState(route)
  const [settings, setSettings] = useState<Settings>()
  const [source, setSource] = useState<Source>()
  const [result, setResult] = useState<Result>()
  const [detectorResult, setDetectorResult] = useState<Result>()
  const [predictionRevision, advancePrediction] = useState(0)
  const [detectorRevision, advanceDetection] = useState(0)
  const [explain, setExplain] = useState(() => {
    try { return localStorage.getItem('watts-explain') === 'on' } catch { return false }
  })

  function toggleExplain(next: boolean) {
    setExplain(next)
    try { localStorage.setItem('watts-explain', next ? 'on' : 'off') } catch { /* Use the setting for this session. */ }
  }
  const [utility, setUtility] = useState<Utility>(data.scanDefaults?.utility ?? 'electricity')
  const [scanFailed, setScanFailed] = useState(false)
  const [dateOrigin, setDateOrigin] = useState<'photo' | 'today' | 'manual'>('today')
  const [savedScan, setSavedScan] = useState(false)
  const [deleted, setDeleted] = useState<{ reading: Reading; position: number }>()
  const [conflictLocation, setConflictLocation] = useState<string>()
  const [highlightedReading, setHighlightedReading] = useState<string>()
  const [forecastUtility, setForecastUtility] = useState<Utility>('electricity')
  const [readingDate, setReadingDate] = useState(today)
  const [reading, setReading] = useState<ReadingDraft>({ value: '' })
  const { value } = reading
  const [modelReading, setModelReading] = useState<ReadingDraft>({ value: '' })
  const [saveConflict, setSaveConflict] = useState<{ message: string; reading: Reading }>()
  const [house, setHouse] = useState(data.scanDefaults?.house ?? data.current)
  const [edited, setEdited] = useState(false)
  const [pending, setPending] = useState<Utility>()
  const [working, setBusy] = useState('')
  const [cropPending, setCropPending] = useState(false)
  const busy = working || (cropPending ? 'Updating reading…' : '')
  const [error, setError] = useState('')
  const [confirmation, setConfirmation] = useState('')
  const [sheet, setSheet] = useState<'settings' | 'house'>()
  useEffect(() => {
    if (!confirmation && (!error || sheet || pending)) return
    const timer = window.setTimeout(() => {
      setConfirmation(''); setSavedScan(false); setDeleted(undefined)
      if (!sheet && !pending) setError('')
    }, error ? 6500 : savedScan || deleted ? 9000 : 3200)
    return () => window.clearTimeout(timer)
  }, [confirmation, error, sheet, pending, savedScan, deleted])
  const main = useRef<HTMLElement>(null)
  const changing = useRef(false)
  const localPreview = source && 'file' in source ? source.preview : undefined
  useEffect(() => () => { if (localPreview) URL.revokeObjectURL(localPreview) }, [localPreview])

  useEffect(() => {
    let active = true, timer: ReturnType<typeof setTimeout>
    async function poll() {
      try {
        const next = await getSettings()
        if (!active) return
        setSettings(next)
        if (next.phase === 'Loading models') timer = setTimeout(poll, 1000)
      } catch {
        if (active) timer = setTimeout(poll, 2000)
      }
    }
    void poll()
    return () => { active = false; clearTimeout(timer) }
  }, [])

  useEffect(() => {
    function changed() {
      const next = route()
      setScreen(next === 'review' && !result ? 'scan' : next)
    }
    window.addEventListener('hashchange', changed)
    changed()
    return () => window.removeEventListener('hashchange', changed)
  }, [result])

  function go(next: Screen) {
    setScreen(next)
    setConflictLocation(undefined)
    if (location.hash !== '#' + next) history.pushState(null, '', '#' + next)
    requestAnimationFrame(() => {
      main.current?.focus({ preventScroll: true })
      window.scrollTo({ top: 0, behavior: 'instant' })
    })
  }

  function resetScan() {
    setSource(undefined); setResult(undefined); setConfirmation(''); setError('')
    setScanFailed(false); setSavedScan(false); setDeleted(undefined); setSaveConflict(undefined)
    go('scan')
  }

  function usePrediction(next: Result, selected: Utility) {
    const nextValue = formatSuggestion(next.digits ?? '', selected, house)
    setResult(next); setDetectorResult(next); setUtility(selected)
    advancePrediction(value => value + 1); advanceDetection(value => value + 1)
    setReading(nextValue); setModelReading(nextValue); setEdited(false)
  }

  function reviewLiveFrame(file: File, prediction: Result) {
    const preview = URL.createObjectURL(file)
    setSource({ file, preview })
    usePrediction({ ...prediction, photo: preview }, utility)
    setReadingDate(today()); setDateOrigin('today')
    setScanFailed(false); setError(''); setConfirmation(''); setSaveConflict(undefined)
    go('review')
  }

  async function run(input: Source, selected: Utility, action: 'scan' | 'utility') {
    if (changing.current) return
    if ('file' in input && input.file.size > 20 * 1024 * 1024) {
      setError('Choose a photo up to 20 MB.')
      return
    }
    const selectedAt = performance.now()
    if (action === 'scan') setUtility(selected)
    if (action === 'scan') {
      if ('file' in input && !input.preview) input = { ...input, preview: URL.createObjectURL(input.file) }
      setSource(input)
      setScanFailed(false); setResult(undefined)
    }
    changing.current = true
    setBusy('Reading meter…')
    setError(''); setConfirmation(''); setSaveConflict(undefined)
    try {
      const [next, captured] = await Promise.all([
        readPhoto(input, selected, undefined, action === 'scan' ? undefined : result?.photoId),
        action === 'scan' && 'file' in input ? photoCaptureDate(input.file) : undefined,
      ])
      if (!next.photo) next.photo = ('file' in input && input.preview) || result?.photo || ''
      usePrediction(next, selected)
      if (action === 'scan') {
        setReadingDate(captured ?? today())
        setDateOrigin(captured ? 'photo' : 'today')
        setSheet(undefined); go('review')
        requestAnimationFrame(() => requestAnimationFrame(() =>
          performance.measure('meter-selection-to-review', { start: selectedAt })))
      }
    } catch (problem) {
      if (action === 'scan') setScanFailed(true)
      setError(message(problem))
      try { setSettings(await getSettings()) } catch { /* Keep the photo and inputs available for retry. */ }
    } finally {
      changing.current = false
      setBusy('')
    }
  }

  function store(next: Data) {
    persist(next)
    setData(next)
  }

  function formatSuggestion(digits: string, selected: Utility, selectedHouse: string, reference?: string): ReadingDraft {
    if (!/^[0-9]+$/.test(digits)) return { value: digits }
    const prior = [...data.readings].reverse().find(reading => reading.utility === selected && reading.house === selectedHouse)
    const places = (reference ?? prior?.value)?.split('.')[1]?.length ?? 0
    const padded = digits.padStart(places, '0')
    return formatReading(padded, padded.length - places)
  }

  function resetDigits() {
    const { digits, point } = splitReading(reading)
    const original = splitReading(modelReading).digits
    const next = digits ? formatReading(original, Math.max(0, original.length - (digits.length - point))) : modelReading
    setReading(next)
    setEdited(next.value !== modelReading.value)
    setSaveConflict(undefined)
  }

  function selectReadingHouse(next: string) {
    setHouse(next)
    setSaveConflict(undefined)
    if (result?.digits) {
      const formatted = formatSuggestion(result.digits, utility, next)
      setModelReading(formatted)
      if (!edited) setReading(formatted)
    }
  }

  function save() {
    if (!validReading(value) || !validReadingDate(readingDate) || busy) return
    const record = { id: id(), utility, value, house, date: readingDate }
    const issue = readingOrderIssue(record, data.readings)
    if (issue) {
      const reading = conflictingReading(record, data.readings)
      if (reading) setSaveConflict({ message: issue, reading })
      return
    }
    try {
      store({ ...data, readings: [...data.readings, record], current: house || data.current, scanDefaults: { utility, house } })
      setResult(undefined); setSource(undefined); setError(''); setSaveConflict(undefined)
      setDeleted(undefined); setSavedScan(true); setConfirmation('Reading saved.')
      if (house) {
        setForecastUtility(utility)
        setHighlightedReading(record.id)
      }
      go(house ? 'forecast' : 'scan')
    } catch { setError('Couldn’t save on this device. Your reading is still here.') }
  }

  function addHouse(name: string) {
    const existing = data.houses.find(item => item.name.toLowerCase() === name.toLowerCase())
    const entry = existing ?? { id: id(), name, cycles: {} }
    store({ ...data, houses: existing ? data.houses : [...data.houses, entry],
      current: screen === 'forecast' ? entry.id : data.current })
    selectReadingHouse(entry.id)
    setSheet(undefined)
  }

  const selectedHouse = data.houses.find(item => item.id === (conflictLocation ?? data.current)) ?? data.houses[0]
  function saveBilling(billing: Billing) {
    if (!selectedHouse) return
    store({ ...data, houses: data.houses.map(item => item.id === selectedHouse.id
      ? { ...item, billing: { ...item.billing, [forecastUtility]: billing } } : item) })
  }

  const ready = settings?.phase === 'Ready' && !busy
  if (screen === 'home') return <Landing onStart={() => go('scan')} />

  return <>
    <header className="masthead">
      <button className="wordmark" disabled={!!busy} onClick={resetScan}><span className="brand-mark" aria-hidden="true"><Icon name="meter" /></span>Watt’s the Meter?</button>
      <button className="text-button settings-link" disabled={!settings || !!busy} onClick={async () => {
        setError('')
        try { setSettings(await getSettings()); setSheet('settings') }
        catch (problem) { setError(message(problem)) }
      }}><Icon name="settings" />Settings</button>
    </header>
    <div className="workspace">
      <aside className="sidebar"><nav aria-label="Meter reader">
        {routes.map(item => <button type="button" key={item} className="nav-item" disabled={!!busy || (item === 'review' && !result)}
          aria-current={screen === item ? 'page' : undefined} onClick={() => {
            setError(''); setConfirmation(''); go(item)
          }}>{item === 'scan' ? 'Scan' : item === 'review' ? 'Review reading' : 'Bill forecast'}</button>)}
      </nav></aside>
      <main id="screen" tabIndex={-1} ref={main}>
        <div className="screen-heading"><h1>{titles[screen]}</h1></div>
        {screen === 'scan' && settings?.phase === 'Model unavailable' && <Notice error>Meter reader unavailable. Open Settings to reload it.</Notice>}
        {screen === 'scan' && (!settings || settings.phase === 'Loading models') && <p className="startup" role="status">{settings ? 'Loading meter reader…' : 'Connecting to meter reader…'}</p>}
        {screen === 'scan' && <Scan preview={localPreview} busy={!!busy && busy !== 'Loading models…'} ready={ready && !sheet}
          utility={utility} onUtility={setUtility} location={<ChoiceField label="Location" value={house} disabled={!!busy}
            options={[...data.houses.map(item => ({ value: item.id, label: item.name })),
              { value: '', label: 'Save unlinked' }, { value: 'new', label: 'Add a house…' }]}
            onChange={next => { if (next === 'new') setSheet('house'); else selectReadingHouse(next) }}/>}
          onRetry={scanFailed && source ? () => void run(source, utility, 'scan') : undefined}
          onRead={input => void run(input, utility, 'scan')} onReviewLive={reviewLiveFrame}
          testPhotos={explain ? settings?.samples : undefined}
          onTestPhoto={photo => void run({ sample: photo.id }, photo.utility, 'scan')} />}
        {screen === 'review' && result && source && <Review result={result} reading={reading} utility={utility} houses={data.houses}
          digitsChanged={splitReading(reading).digits !== splitReading(modelReading).digits} explain={explain} source={source} detectorResult={detectorResult}
          modelSelection={JSON.stringify(settings?.active)} predictionRevision={predictionRevision} detectorRevision={detectorRevision}
          date={readingDate} dateSource={dateOrigin}
          onDate={next => { setReadingDate(next); setDateOrigin('manual'); setSaveConflict(undefined) }}
          onResetDigits={resetDigits}
          saveIssue={saveConflict?.message} onSaveIssueNavigate={saveConflict ? () => {
            setForecastUtility(saveConflict.reading.utility)
            setHighlightedReading(saveConflict.reading.id)
            go('forecast')
            setConflictLocation(saveConflict.reading.house)
            requestAnimationFrame(() => {
              const row = document.getElementById('reading-' + saveConflict.reading.id)
              row?.scrollIntoView({ block: 'center' })
              row?.focus({ preventScroll: true })
            })
          } : undefined}
          house={house} busy={busy} onValue={next => { setReading(next); setEdited(true); setSaveConflict(undefined) }}
          onUtility={next => {
            if (next === utility) return
            if (edited) setPending(next)
            else void run(source, next, 'utility')
          }} onHouse={next => { if (next === 'new') setSheet('house'); else selectReadingHouse(next) }}
          editor={<fieldset className="editor-field" disabled={!!working}>
            <CropEditor key={utility} result={result} lock={setCropPending} manualEdits={edited}
              read={box => readPhoto(source, utility, box, result.photoId)}
              accept={next => {
                setResult({ ...next, photo: next.photo || result.photo })
                advancePrediction(value => value + 1)
                const formatted = formatSuggestion(next.digits ?? '', utility, house, edited ? modelReading.value || undefined : value || undefined)
                setModelReading(formatted)
                if (!edited) { setReading(formatted); setSaveConflict(undefined) }
              }} />
          </fieldset>} onRetake={resetScan} onSave={save} />}
        {screen === 'forecast' && <Forecast house={selectedHouse} houses={data.houses} readings={data.readings} utility={forecastUtility} highlightedReading={highlightedReading}
          onUtility={setForecastUtility} onLink={recordId => {
            const record = data.readings.find(r => r.id === recordId && !r.house)
            if (!selectedHouse || !record) return
            const linked = { ...record, house: selectedHouse.id }
            const issue = readingOrderIssue(linked, data.readings)
            if (issue) { setError(issue); return }
            try { store({ ...data, readings: data.readings.map(r => r.id === recordId ? linked : r) }); setError('') }
            catch { setError('Couldn’t link this reading on this device.') }
          }} onAddHouse={() => setSheet('house')} onSave={saveBilling}
          onRecord={(date, value, recordId) => {
            const existing = recordId ? data.readings.find(r => r.id === recordId) : undefined
            if (recordId && !existing) return 'This reading is no longer available.'
            if (!existing && !selectedHouse) return 'Select a house before adding a reading.'
            const reading = existing ? { ...existing, date, value }
              : { id: id(), date, value, utility: forecastUtility, house: selectedHouse!.id }
            const issue = readingOrderIssue(reading, data.readings)
            if (issue) return issue
            store({ ...data, readings: recordId ? data.readings.map(r => r.id === recordId ? reading : r)
              : [...data.readings, reading] })
            setHighlightedReading(reading.id)
            setConfirmation(recordId ? 'Reading updated.' : 'Reading saved.')
            go('forecast')
          }} onDelete={recordId => {
            const position = data.readings.findIndex(r =>
              r.id === recordId && (!r.house || r.house === selectedHouse?.id) && r.utility === forecastUtility)
            if (position < 0) return
            const reading = data.readings[position]
            store({ ...data, readings: data.readings.filter(r => r.id !== recordId) })
            setSavedScan(false); setDeleted({ reading, position }); setConfirmation('Reading deleted.')
          }} onHouse={next => {
            try { store({ ...data, current: next }); setConflictLocation(undefined); setError('') }
            catch { setError('Couldn’t save the selected house on this device.') }
          }} />}
      </main>
    </div>
    {(confirmation || (error && !sheet && !pending)) && <div className="notice-overlay">
      {error && !sheet && !pending ? <Notice error>{error}</Notice> : <Notice><span className="notice-content">{confirmation}
        {savedScan && confirmation === 'Reading saved.' && <button className="text-button" onClick={resetScan}>Scan another</button>}
        {deleted && confirmation === 'Reading deleted.' && <button className="text-button" onClick={() => {
          try {
            const readings = [...data.readings]
            readings.splice(deleted.position, 0, deleted.reading)
            store({ ...data, readings })
            setHighlightedReading(deleted.reading.id)
            setDeleted(undefined); setConfirmation('Reading restored.')
          } catch { setError('Couldn’t restore this reading on this device.') }
        }}>Undo</button>}
      </span></Notice>}
    </div>}
    {sheet === 'house' && <HouseForm onClose={() => setSheet(undefined)} onAdd={addHouse} />}
    {sheet === 'settings' && settings && <ModelSettings settings={settings} explain={explain} onExplain={toggleExplain} busy={busy} error={error} onClose={() => { setSheet(undefined); setError('') }}
      onApply={async choice => {
        setBusy('Loading models…'); setError('')
        try {
          await api('/api/settings', { method: 'POST', body: JSON.stringify(choice) })
          setSheet(undefined)
        } catch (problem) { setError(message(problem)) }
        finally {
          try { setSettings(await getSettings()) } catch { /* The next request will show the connection error. */ }
          setBusy('')
        }
      }} />}
    {pending && source && <Sheet title="Change meter type" onClose={() => setPending(undefined)}>
      <ChangeUtility utility={pending} onCancel={() => setPending(undefined)} onConfirm={() => {
        setPending(undefined); void run(source, pending, 'utility')
      }} />
    </Sheet>}
  </>
}

function HouseForm({ onAdd, onClose }: { onAdd: (name: string) => void; onClose: () => void }) {
  const [name, setName] = useState(''), [error, setError] = useState('')
  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    try { onAdd(name.trim()) } catch { setError('Couldn’t save the house on this device.') }
  }
  return <Sheet title="Add a house" onClose={onClose}>
    <form className="stack" onSubmit={submit}>
      <label className="field">House name<input required value={name} maxLength={64} onChange={e => setName(e.target.value)} /></label>
      {error && <Notice error>{error}</Notice>}
      <button className="btn primary" type="submit">Add house</button>
    </form>
  </Sheet>
}

function ModelSettings({ settings, busy, error, onClose, onApply, explain, onExplain }: {
  explain: boolean; onExplain: (enabled: boolean) => void
  settings: Settings; busy: string; error: string; onClose: () => void
  onApply: (choice: { detector: string; reader: string }) => void
}) {
  const [choice, setChoice] = useState({ detector: settings.active.detector ?? settings.defaults.detector ?? '',
    reader: settings.active.reader ?? settings.defaults.reader ?? '' })
  return <Sheet title="Settings" onClose={onClose} busy={!!busy}>
    <div className="stack">
      {error && <Notice error>{error}</Notice>}
      {(['detector', 'reader'] as const).map(stage => <ChoiceField key={stage}
        label={stage === 'detector' ? 'Register detector' : 'Digit reader'} value={choice[stage]} disabled={!!busy}
        placeholder="Unavailable" options={settings.choices[stage].map(item => ({ value: item, label: item }))}
        onChange={value => setChoice({ ...choice, [stage]: value })}/>)}
      <button className="btn primary" disabled={!!busy || !choice.detector || !choice.reader} onClick={() => onApply(choice)}>{busy || 'Apply models'}</button>
      <label className="explain-setting"><input type="checkbox" checked={explain}
        onChange={event => onExplain(event.target.checked)} /> Dev mode</label>
    </div>
  </Sheet>
}

createRoot(document.getElementById('root')!).render(<App />)
