import { useState, type FormEvent } from 'react'
import { ChoiceField, DateField } from './Fields'
import { currencies, currencyFormatter, dateLabel, day, names, number, today, trackerEstimate, units, usageSeries, validReading, validReadingDate, type Billing, type Currency, type House, type Reading, type Utility } from './domain'
import { Notice, Sheet, UtilitySwitch } from './ui'

type Props = {
  house?: House; houses: House[]; readings: Reading[]; utility: Utility
  onUtility: (value: Utility) => void; onHouse: (id: string) => void; onAddHouse: () => void
  onSave: (billing: Billing) => void; onRecord: (date: string, value: string, id?: string) => string | void
  highlightedReading?: string
  onLink: (id: string) => void; onDelete: (id: string) => void
}

const billingDate = new Intl.DateTimeFormat('en-US', {
  month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC',
})
const formatBillingDate = (date: string) => billingDate.format(new Date(date + 'T00:00:00Z'))

function ForecastAmount({ value }: { value: string }) {
  return <strong className="tracker-number">
    <span className="sr-only">{value}</span>
    <span aria-hidden="true" key={value}>
      {Array.from(value, (symbol, index) => /[0-9]/.test(symbol)
        ? <span key={index} className="rolling-digit" style={{ animationDelay: Math.min(index, 7) * 11 + 'ms' }}>{symbol}</span>
        : symbol)}
    </span>
  </strong>
}

function Trend({ estimate, unit, billing, latest, highlightedDate, onSelect }: {
  estimate: ReturnType<typeof trackerEstimate>; unit: string; billing?: Billing; latest?: Reading; highlightedDate?: string; onSelect: (date: string | undefined, monthly: boolean) => void
}) {
  const [monthly, setMonthly] = useState(false)
  const [cost, setCost] = useState(false)
  const [selectedDate, setSelectedDate] = useState(highlightedDate ?? latest?.date)
  const rate = Number(billing?.rate) || 0
  const currency = billing?.currency ?? 'PHP'
  const format = currencyFormatter(currency).format
  const showCost = cost && rate > 0
  const points = usageSeries(estimate.points, monthly)
  const first = points[0], last = points.at(-1)
  const projection = monthly ? undefined : estimate.projection
  const projected = (last?.value ?? 0) + (estimate.dailyUse ?? 0) *
    (projection && last ? day(projection.end) - day(last.date) : 0)
  const endDate = projection?.end ?? last?.date ?? ''
  const start = day(first?.date ?? ''), end = day(endDate)
  const max = points.reduce((highest, point) => Math.max(highest, point.value), Math.max(projected, 1))
  const x = (date: string) => start === end ? 188 : 44 + (day(date) - start) / (end - start) * 280
  const y = (value: number) => 160 - value / max * 118
  const label = (value: number) => showCost ? format(value * rate) : number.format(value) + ' ' + unit
  const targets = projection ? [...points, { date: projection.end, value: projected }] : points
  const selected = targets.find(point => point.date === selectedDate)
  return <div className="stack">
    <header className="tracker-chart-head">
      <h2>Usage history</h2>
      <div className="tracker-controls">
        <ChoiceField compact label="Usage period" value={monthly ? 'monthly' : 'cumulative'}
          options={[{ value: 'cumulative', label: 'Cumulative' }, { value: 'monthly', label: 'Monthly' }]}
          onChange={value => { setMonthly(value === 'monthly'); setSelectedDate(undefined); onSelect(undefined, value === 'monthly') }}/>
        <ChoiceField compact label="Chart units" value={showCost ? 'cost' : 'usage'}
          options={[{ value: 'usage', label: unit }, { value: 'cost', label: currency, disabled: !rate }]}
          onChange={value => setCost(value === 'cost')}/>
      </div>
    </header>
    {latest && <div><p className="help">Latest reading · {latest.date}</p>
      <strong className="tracker-number">{latest.value.replace(/^0+(?=\d)/, '')} <small>{unit}</small></strong></div>}
    {!rate && <p className="help">Set a unit rate in Billing settings to view estimated cost.</p>}
    {first && last ? <figure className="tracker-plot">
      <svg className="chart" viewBox="0 0 368 194" role="img" aria-label={(monthly ? 'Monthly' : 'Cumulative') +
        ' usage in ' + (showCost ? currency : unit) }>
        {[0, .5, 1].map(fraction => <g key={fraction}>
          <path className="grid" d={'M20 ' + y(max * fraction) + 'H348'}/>
        </g>)}
        {!monthly && points.length > 1 && <polyline className="actual" points={points.map(p => x(p.date)+','+y(p.value)).join(' ')}/>}
        {projection && <line className="projection" x1={x(last.date)} y1={y(last.value)}
          x2={x(projection.end)} y2={y(projected)}/>}
        {points.map(p => monthly
          ? <rect key={p.date} className="monthly-bar" x={x(p.date) - 5} y={Math.min(y(p.value), 158)} width="10" height={Math.max(2, 160-y(p.value))}/>
          : <circle key={p.date} className="mark" cx={x(p.date)} cy={y(p.value)} r="4"/>)}
        <text x={x(first.date)} y="186" textAnchor={start===end?'middle':'start'}>{dateLabel(first.date, monthly)}</text>
        {start!==end && <text x="324" y="186" textAnchor="end">{dateLabel(endDate, monthly)}</text>}
      </svg>
      {targets.map(point => {
        const date = dateLabel(point.date, monthly)
        const projectedPoint = point.date === projection?.end
        const top = y(point.value)
        const barHeight = monthly ? (160 - top) / 194 * 100 : 0
        return <button key={point.date} className="chart-target" type="button"
          style={{ left: x(point.date) / 368 * 100 + '%', top: (top / 194 * 100 + barHeight / 2) + '%',
            height: monthly ? 'max(30px, ' + barHeight + '%)' : undefined }}
          aria-label={(projectedPoint ? 'Projected ' : '') + date + ' · ' + label(point.value)}
          aria-pressed={selectedDate === point.date}
          onClick={() => { const next = selectedDate === point.date ? undefined : point.date; setSelectedDate(next); onSelect(projectedPoint ? undefined : next, monthly) }} />
      })}
      {selected && <output className="chart-tooltip" key={selected.date}>
        {dateLabel(selected.date, monthly)} · {label(selected.value)}{selected.date === projection?.end ? ' projected' : ''}{monthly && 'days' in selected ? ' · ' + selected.days + ' days covered' : ''}
      </output>}
    </figure> : <p className="help">{monthly ? 'Add readings on two different dates to see monthly usage.' : 'Add a dated meter reading to start the chart.'}</p>}
  </div>
}

function ReadingForm({entry, unit, save, close}: {entry?: Reading; unit: string; close: () => void; save: Props['onRecord']}) {
  const [date, setDate] = useState(entry?.date ?? today()), [value, setValue] = useState(entry?.value ?? '')
  const [error, setError] = useState('')
  function submit(e: FormEvent) {
    e.preventDefault()
    if (!validReadingDate(date)) { setError('Choose today or an earlier date.'); return }
    if (!validReading(value)) { setError('Enter the cumulative reading shown on the meter.'); return }
    try {
      const issue = save(date, value, entry?.id)
      if (issue) { setError(issue); return }
      close()
    } catch { setError('Couldn’t save this reading on this device.') }
  }
  return <Sheet title={entry?'Edit reading':'Add reading'} onClose={close}><form className="stack" onSubmit={submit}>
    <DateField label="Reading date" value={date} onChange={setDate}/>
    <label className="field">Meter reading ({unit})<input required inputMode="decimal" maxLength={18} value={value}
      onChange={e=>setValue(e.target.value.replace(',','.'))}/></label>
    {error && <Notice error>{error}</Notice>}<button className="btn primary">Save reading</button>
  </form></Sheet>
}

function BillingForm({billing, unit, save, close}: {billing?: Billing; unit: string; close: () => void; save: Props['onSave']}) {
  const [closing, setClosing] = useState(String(billing?.closingDay ?? '')), [rate, setRate] = useState(billing?.rate ?? '')
  const [currency, setCurrency] = useState<Currency>(billing?.currency ?? 'PHP')
  const [error, setError] = useState('')
  function submit(e: FormEvent) {
    e.preventDefault()
    if (!Number.isInteger(+closing) || +closing<1 || +closing>31) { setError('Choose a closing day from 1 to 31.'); return }
    if (rate && (!Number.isFinite(+rate) || +rate<=0)) { setError('Enter a positive rate, or leave it blank.'); return }
    try { save({closingDay:+closing, rate, currency}); close() } catch { setError('Couldn’t save these settings on this device.') }
  }
  return <Sheet title="Billing settings" onClose={close}><form className="stack" onSubmit={submit}>
    <label className="field">Monthly closing day<input required type="number" min="1" max="31" value={closing} onChange={e=>setClosing(e.target.value)}/></label>
    <p className="help">Use the reading day on your bill. Shorter months use their last day.</p>
    <ChoiceField label="Currency" value={currency} options={[...currencies]}
      onChange={value => setCurrency(value as Currency)}/>
    <label className="field">Rate per {unit} ({currency}, optional)<input inputMode="decimal" value={rate} onChange={e=>setRate(e.target.value.replace(',','.'))}/></label>
    {error && <Notice error>{error}</Notice>}<button className="btn primary">Save settings</button>
  </form></Sheet>
}

export function Forecast(props: Props) {
  const {house, houses, readings, utility} = props
  const [form,setForm] = useState<'billing'|'reading'|'delete'>(), [entry,setEntry] = useState<Reading>()
  const [deleteError, setDeleteError] = useState('')
  const [selectedChart, setSelectedChart] = useState<{date: string; monthly: boolean}>()
  const history = readings.filter(r=>r.house===house?.id && r.utility===utility)
  const recent = [...history].reverse().sort((a,b)=>b.date.localeCompare(a.date))
  const unlinked = readings.filter(r=>!r.house && r.utility===utility)
  const billing = house?.billing?.[utility], estimate = trackerEstimate(history,billing)
  const unit = units[utility], latest = recent[0], projection = estimate.projection
  const previous = latest && recent.find(r => r.date < latest.date)
  const highlighted = history.find(r => r.id === props.highlightedReading)
  const focusReading = highlighted ?? latest
  const formatCost = currencyFormatter(billing?.currency).format
  const rate = Number(billing?.rate) || 0
  function openReading(r?: Reading) { setEntry(r); setForm('reading') }
  function recordActions(reading: Reading) {
    return <div className="record-actions">
      <button className="text-button" aria-label={'Edit '+reading.date+' reading '+reading.value}
        onClick={() => openReading(reading)}>Edit</button>
      <button className="text-button" aria-label={'Delete '+reading.date+' reading '+reading.value}
        onClick={() => { setEntry(reading); setDeleteError(''); setForm('delete') }}>Delete</button>
    </div>
  }
  return <section className="stack tracker">
    <div className="forecast-top">
      {house ? <ChoiceField label="Location" value={house.id} onChange={id=>id==='new'?props.onAddHouse():props.onHouse(id)}
        options={[...houses.map(h=>({value:h.id,label:h.name})),{value:'new',label:'Add a house…'}]}/>
        : <button className="btn primary" onClick={props.onAddHouse}>Add a house</button>}
      <UtilitySwitch value={utility} onChange={props.onUtility}/>
    </div>
    {house ? <>
      <div className="tracker-grid">
        <section className="panel">
          <Trend key={JSON.stringify([house.id, utility, focusReading?.id, focusReading?.date, focusReading?.value])}
            estimate={estimate} unit={unit} billing={billing} latest={latest} highlightedDate={focusReading?.date}
            onSelect={(date, monthly) => setSelectedChart(date ? {date, monthly} : undefined)}/>
          {latest && previous && <p className="help">{number.format(Number(latest.value) - Number(previous.value))} {unit} over {day(latest.date)-day(previous.date)} days since previous reading</p>}
        </section>
        <section className="inset estimate stack"><h2>Next billing cycle</h2>
          {projection ? <>
            <p>{formatBillingDate(projection.start)} – {formatBillingDate(projection.end)}</p>
            <ForecastAmount value={rate > 0 ? formatCost(projection.usage * rate) : number.format(projection.usage)+' '+unit}/>
            <p className="help">{number.format(projection.usage)} {unit} over {day(projection.end)-day(projection.start)} days · {number.format(estimate.dailyUse!)} {unit}/day · {projection.method === 'regression' ? 'Linear regression' : 'Daily average'}</p>
          </> : <p>{estimate.hint}</p>}
          {!projection && estimate.points.length < 2 && <button className="btn self-start" onClick={() => openReading()}>Add earlier reading</button>}
          {billing && <p className="help">Closing day {billing.closingDay} · {billing.rate ? formatCost(rate)+'/'+unit : 'Rate unset'}</p>}
          <button className="btn self-start" onClick={()=>setForm('billing')}>{billing ? 'Billing settings' : 'Set closing day'}</button>
        </section>
      </div>
      <section className="panel stack"><div className="tracker-head"><h2>Previous records</h2>
        <div className="row wrap"><button className="text-button" disabled={!recent.length} onClick={() => {
          const escape = (value: string) => '"' + value.replaceAll('"', '""') + '"'
          const csv = ['Date,Reading,Unit,House', ...recent.map(r => [r.date, r.value, unit, house.name].map(escape).join(','))].join('\r\n')
          const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
          const anchor = document.createElement('a')
          anchor.href = url; anchor.download = 'meter-readings.csv'; anchor.click()
          setTimeout(() => URL.revokeObjectURL(url), 1000)
        }}>Export CSV</button><button className="btn" onClick={()=>openReading()}>Add reading</button></div></div>
        {recent.length ? <table className="tracker-table"><thead><tr><th>Date</th><th>Reading ({unit})</th><th><span className="sr-only">Actions</span></th></tr></thead>
          <tbody>{recent.map(r=><tr key={r.id} id={"reading-" + r.id} tabIndex={-1} className={(selectedChart ? (selectedChart.monthly ? r.date.slice(0,7) === selectedChart.date.slice(0,7) : r.date === selectedChart.date) : r.id === highlighted?.id) ? 'highlighted-record' : undefined}>
            <td>{r.date}</td><td>{r.value}</td><td>{recordActions(r)}</td></tr>)}</tbody></table>
          : <p className="help">Your confirmed scans and manually entered readings will appear here.</p>}
      </section>
    </> : <div className="empty stack"><h2>Start tracking {names[utility].toLowerCase()}</h2><p>Add a house, then enter a previous reading or save a scan to it.</p></div>}
    {!!unlinked.length && <details><summary>Unlinked readings ({unlinked.length})</summary>
      {[...unlinked].reverse().map(r=><div className="data-row" key={r.id}><span>{r.date} · {r.value} {unit}</span>
        <div className="row wrap unlinked-actions">
          {house && <button className="text-button" onClick={()=>props.onLink(r.id)}>Link to {house.name}</button>}
          {recordActions(r)}
        </div></div>)}</details>}
    {form==='reading' && <ReadingForm entry={entry} unit={unit} save={props.onRecord} close={()=>setForm(undefined)}/>}
    {form==='delete' && entry && <Sheet title="Delete reading?" onClose={()=>setForm(undefined)}>
      <div className="stack">
        <p>{entry.date} · {entry.value} {unit}</p>
        {deleteError && <Notice error>{deleteError}</Notice>}
        <div className="row wrap">
          <button className="btn" onClick={()=>setForm(undefined)}>Cancel</button>
          <button className="btn primary" onClick={() => {
            try { props.onDelete(entry.id); setForm(undefined) }
            catch { setDeleteError('Couldn’t delete this reading on this device.') }
          }}>Delete reading</button>
        </div>
      </div>
    </Sheet>}
    {form==='billing' && <BillingForm billing={billing} unit={unit} save={props.onSave} close={()=>setForm(undefined)}/>}
  </section>
}
