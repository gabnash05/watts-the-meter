import { ChoiceField } from './Fields'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { api, getSettings, message, photoCaptureDate, readPhoto, type Source } from './api'
import { load, persist, readingOrderIssue, today, validReading, validReadingDate, type Billing, type Data, type Result, type Settings, type Utility } from './domain'
import { Scan } from './Scan'
import { ChangeUtility, Review } from './Review'
import { Forecast } from './Forecast'
import { CropEditor } from './CropEditor'
import { Icon, Notice, Sheet } from './ui'
import './tokens.css'
import './components.css'
import './app.css'
import './instrument.css'

type Screen = 'scan' | 'review' | 'forecast'
const routes: Screen[] = ['scan', 'review', 'forecast']
const titles = { scan: 'Scan Meter', review: 'Review reading', forecast: 'Bill forecast' }
function route(): Screen {
  const value = location.hash.slice(1)
  return routes.includes(value as Screen) ? value as Screen : 'scan'
}
const id = () => Array.from(crypto.getRandomValues(new Uint32Array(4)), word => word.toString(16).padStart(8, '0')).join('')

function App() {
  const [data, setData] = useState(load)
  const [screen, setScreen] = useState(route)
  const [settings, setSettings] = useState<Settings>()
  const [source, setSource] = useState<Source>()
  const [result, setResult] = useState<Result>()
  const [utility, setUtility] = useState<Utility>('electricity')
  const [highlightedReading, setHighlightedReading] = useState<string>()
  const [forecastUtility, setForecastUtility] = useState<Utility>('electricity')
  const [readingDate, setReadingDate] = useState(today)
  const [value, setValue] = useState('')
  const [house, setHouse] = useState(data.current)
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
      setConfirmation('')
      if (!sheet && !pending) setError('')
    }, error ? 6500 : 3200)
    return () => window.clearTimeout(timer)
  }, [confirmation, error, sheet, pending])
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
    if (location.hash !== '#' + next) history.pushState(null, '', '#' + next)
    requestAnimationFrame(() => {
      main.current?.focus({ preventScroll: true })
      window.scrollTo({ top: 0, behavior: 'instant' })
    })
  }

  function resetScan() {
    setSource(undefined); setResult(undefined); setConfirmation(''); setError('')
    go('scan')
  }

  async function run(input: Source, selected: Utility, action: 'scan' | 'utility') {
    if (changing.current) return
    if ('file' in input && input.file.size > 20 * 1024 * 1024) {
      setError('Choose a photo up to 20 MB.')
      return
    }
    const selectedAt = performance.now()
    if (action === 'scan') {
      if ('file' in input) input = { ...input, preview: URL.createObjectURL(input.file) }
      setSource(input)
    }
    changing.current = true
    setBusy('Reading meter…')
    setError(''); setConfirmation('')
    try {
      const [next, captured] = await Promise.all([
        readPhoto(input, selected, undefined, action === 'scan' ? undefined : result?.photoId),
        action === 'scan' && 'file' in input ? photoCaptureDate(input.file) : undefined,
      ])
      if (!next.photo) next.photo = ('file' in input && input.preview) || result?.photo || ''
      const nextValue = formatSuggestion(next.digits ?? '', selected, action === 'scan' ? data.current : house)
      setResult(next)
      setUtility(selected)
      setValue(nextValue); setEdited(false)
      if (action === 'scan') {
        setReadingDate(captured ?? today())
        setHouse(data.current); setSheet(undefined); go('review')
        requestAnimationFrame(() => requestAnimationFrame(() =>
          performance.measure('meter-selection-to-review', { start: selectedAt })))
      }
    } catch (problem) {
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

  function formatSuggestion(digits: string, selected: Utility, selectedHouse: string, reference?: string) {
    if (!/^[0-9]+$/.test(digits)) return digits
    const prior = [...data.readings].reverse().find(reading => reading.utility === selected && reading.house === selectedHouse)
    const places = (reference ?? prior?.value)?.split('.')[1]?.length ?? 0
    if (!places) return digits
    const position = Math.max(0, digits.length - places)
    return (digits.slice(0, position) || '0') + '.' + digits.slice(position).padStart(places, '0')
  }

  function selectReadingHouse(next: string) {
    setHouse(next)
    if (result?.digits && !edited) setValue(formatSuggestion(result.digits, utility, next))
  }

  function save() {
    if (!validReading(value) || !validReadingDate(readingDate) || busy) return
    const record = { id: id(), utility, value, house, date: readingDate }
    const issue = readingOrderIssue(record, data.readings)
    if (issue) { setError(issue); return }
    try {
      store({ ...data, readings: [...data.readings, record], current: house || data.current })
      setResult(undefined); setSource(undefined); setError('')
      setConfirmation('Reading saved.')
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

  const selectedHouse = data.houses.find(item => item.id === data.current) ?? data.houses[0]
  function saveBilling(billing: Billing) {
    if (!selectedHouse) return
    store({ ...data, houses: data.houses.map(item => item.id === selectedHouse.id
      ? { ...item, billing: { ...item.billing, [forecastUtility]: billing } } : item) })
  }

  const ready = settings?.phase === 'Ready' && !busy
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
        {screen === 'scan' && <Scan preview={localPreview} busy={!!busy && busy !== 'Loading models…'} ready={ready}
          onRead={input => void run(input, 'electricity', 'scan')} />}
        {screen === 'review' && result && source && <Review result={result} value={value} utility={utility} houses={data.houses}
          date={readingDate} onDate={setReadingDate}
          house={house} busy={busy} onValue={next => { setValue(next); setEdited(true) }}
          onUtility={next => {
            if (next === utility) return
            if (edited) setPending(next)
            else void run(source, next, 'utility')
          }} onHouse={next => { if (next === 'new') setSheet('house'); else selectReadingHouse(next) }}
          editor={<fieldset className="editor-field" disabled={!!working}>
            <CropEditor key={utility} result={result} lock={setCropPending}
              read={box => readPhoto(source, utility, box, result.photoId)}
              accept={next => {
                setResult({ ...next, photo: next.photo || result.photo })
                if (!edited) setValue(formatSuggestion(next.digits ?? '', utility, house, value || undefined))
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
            if (!selectedHouse) return
            const reading = { id: recordId ?? id(), date, value, utility: forecastUtility, house: selectedHouse.id }
            const issue = readingOrderIssue(reading, data.readings)
            if (issue) return issue
            store({ ...data, readings: recordId ? data.readings.map(r => r.id === recordId ? reading : r)
              : [...data.readings, reading] })
            setHighlightedReading(reading.id)
            setConfirmation(recordId ? 'Reading updated.' : 'Reading saved.')
            go('forecast')
          }} onDelete={recordId => {
            if (!selectedHouse) return
            store({ ...data, readings: data.readings.filter(r =>
              r.id !== recordId || r.house !== selectedHouse.id || r.utility !== forecastUtility) })
            setConfirmation('Reading deleted.')
          }} onHouse={next => {
            try { store({ ...data, current: next }); setError('') }
            catch { setError('Couldn’t save the selected house on this device.') }
          }} />}
      </main>
    </div>
    {(confirmation || (error && !sheet && !pending)) && <div className="notice-overlay">
      {error && !sheet && !pending ? <Notice error>{error}</Notice> : <Notice>{confirmation}</Notice>}
    </div>}
    {sheet === 'house' && <HouseForm onClose={() => setSheet(undefined)} onAdd={addHouse} />}
    {sheet === 'settings' && settings && <ModelSettings settings={settings} busy={busy} error={error} onClose={() => { setSheet(undefined); setError('') }}
      onSample={sample => { setSheet(undefined); go('scan'); void run({ sample }, 'water', 'scan') }}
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

function ModelSettings({ settings, busy, error, onClose, onApply, onSample }: {
  settings: Settings; busy: string; error: string; onClose: () => void
  onApply: (choice: { detector: string; reader: string }) => void; onSample: (sample: string) => void
}) {
  const [choice, setChoice] = useState({ detector: settings.active.detector ?? settings.defaults.detector ?? '',
    reader: settings.active.reader ?? settings.defaults.reader ?? '' })
  const [sample, setSample] = useState('')
  return <Sheet title="Settings" onClose={onClose} busy={!!busy}>
    <div className="stack">
      {error && <Notice error>{error}</Notice>}
      {(['detector', 'reader'] as const).map(stage => <ChoiceField key={stage}
        label={stage === 'detector' ? 'Register detector' : 'Digit reader'} value={choice[stage]} disabled={!!busy}
        placeholder="Unavailable" options={settings.choices[stage].map(item => ({ value: item, label: item }))}
        onChange={value => setChoice({ ...choice, [stage]: value })}/>)}
      <button className="btn primary" disabled={!!busy || !choice.detector || !choice.reader} onClick={() => onApply(choice)}>{busy || 'Apply models'}</button>
      {settings.samples.length > 0 && <details>
        <summary>Test photos</summary>
        <div className="stack"><ChoiceField label="Dryad water meters" value={sample} disabled={!!busy}
          options={[{ value: '', label: 'Choose a photo' }, ...settings.samples.map(item => ({ value: item, label: item }))]}
          onChange={setSample}/>
          <button className="btn" disabled={!sample || !!busy || settings.phase !== 'Ready'} onClick={() => onSample(sample)}>Read test photo</button></div>
      </details>}
    </div>
  </Sheet>
}

createRoot(document.getElementById('root')!).render(<App />)
