import { useEffect, useId, useRef, type ReactNode } from 'react'
import { names, utilities, type Utility } from './domain'

export function Icon({ name }: { name: 'camera' | 'upload' | 'crop' | 'settings' | 'meter' }) {
  const paths = {
    camera: 'M4 7h4l2-3h4l2 3h4v13H4z M16 13a4 4 0 1 1-8 0 4 4 0 0 1 8 0',
    upload: 'M12 16V3m-4 4 4-4 4 4M4 16v5h16v-5',
    crop: 'M7 3v14h14M3 7h14v14',
    settings: 'M4 6h16M4 12h16M4 18h16M8 4v4m8 2v4M9 16v4',
    meter: 'M4 5h16v14H4z M7 9h10v5H7z M7 17h3',
  }
  return <svg className="icon" viewBox="0 0 24 24" aria-hidden="true"><path d={paths[name]} /></svg>
}

export function UtilitySwitch({ value, onChange, disabled }: {
  value: Utility; onChange: (value: Utility) => void; disabled?: boolean
}) {
  return <div className="utility-switch" role="group" aria-label="Utility">
    {utilities.map(utility => <button key={utility} type="button" disabled={disabled}
      aria-pressed={value === utility} onClick={() => onChange(utility)}>{names[utility]}</button>)}
  </div>
}

export function Notice({ children, error }: { children: ReactNode; error?: boolean }) {
  return <div className={'status ' + (error ? 'error' : 'success')} role={error ? 'alert' : 'status'}>{children}</div>
}

export function Sheet({ title, children, onClose, busy, className }: {
  title: string; children: ReactNode; onClose: () => void; busy?: boolean; className?: string
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const id = useId()
  useEffect(() => {
    const node = dialog.current!
    node.showModal()
    return () => { node.close() }
  }, [])
  return <dialog ref={dialog} className={className} aria-labelledby={id}
    onClick={event => { if (className === 'image-viewer' && event.target === event.currentTarget) onClose() }}
    onCancel={event => {
    event.preventDefault()
    if (!busy) onClose()
  }}>
    <div className="sheet-head"><h2 id={id}>{title}</h2>
      <button className="text-button" disabled={busy} onClick={onClose}>Close</button></div>
    {children}
  </dialog>
}
