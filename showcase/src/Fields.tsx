import 'react-day-picker/style.css'
import { useId, useState } from 'react'
import * as Popover from '@radix-ui/react-popover'
import * as Select from '@radix-ui/react-select'
import { DayPicker } from 'react-day-picker'

type Choice = { value: string; label: string; disabled?: boolean }

export function ChoiceField({ label, value, options, onChange, disabled, placeholder, compact }: {
  label: string; value: string; options: Choice[]; onChange: (value: string) => void
  disabled?: boolean; placeholder?: string; compact?: boolean
}) {
  const id = useId()
  // Prefix values because the empty string is a real choice for unlinked readings.
  return <div className="field">
    <label htmlFor={id} className={compact ? "sr-only" : undefined}>{label}</label>
    <Select.Root value={options.some(option => option.value === value) ? '/' + value : ''}
      onValueChange={key => onChange(key.slice(1))} disabled={disabled || !options.length}>
      <Select.Trigger className={compact ? "choice-trigger choice-compact" : "choice-trigger"} id={id}>
        <Select.Value placeholder={placeholder}/><Select.Icon className="choice-arrow">▾</Select.Icon>
      </Select.Trigger>
      <Select.Content className={compact ? "choice-menu choice-compact-menu" : "choice-menu"} position="popper" align={compact ? "end" : "start"} sideOffset={3} collisionPadding={8}>
        <Select.Viewport className="choice-options">
          {options.map(option => <Select.Item key={option.value} value={'/' + option.value} className="choice-option" disabled={option.disabled}>
            <Select.ItemIndicator className="choice-mark">✓</Select.ItemIndicator>
            <Select.ItemText>{option.label}</Select.ItemText>
          </Select.Item>)}
        </Select.Viewport>
      </Select.Content>
    </Select.Root>
  </div>
}

export function DateField({ label, value, onChange }: {
  label: string; value: string; onChange: (value: string) => void
}) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const selected = new Date(value + 'T12:00:00')
  const valid = Number.isFinite(selected.getTime())
  return <div className="field">
    <label htmlFor={id}>{label}</label>
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Anchor asChild>
        <div className="date-line">
          <input id={id} required value={value} placeholder="YYYY-MM-DD" maxLength={10}
            pattern="[0-9]{4}-[0-9]{2}-[0-9]{2}" onChange={e => onChange(e.target.value)}/>
          <Popover.Trigger type="button" aria-label={'Calendar for ' + label}>▦</Popover.Trigger>
        </div>
      </Popover.Anchor>
      <Popover.Content className="calendar" aria-label={label + ' calendar'} align="start" sideOffset={6}
        collisionPadding={8} onOpenAutoFocus={event => event.preventDefault()}>
        <DayPicker mode="single" autoFocus selected={valid ? selected : undefined} defaultMonth={valid ? selected : undefined}
          onSelect={date => {
            if (!date) return
            const pad = (n: number) => String(n).padStart(2, '0')
            onChange([date.getFullYear(), pad(date.getMonth()+1), pad(date.getDate())].join('-'))
            setOpen(false)
          }}/>
      </Popover.Content>
    </Popover.Root>
  </div>
}
