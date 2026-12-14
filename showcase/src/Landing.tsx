import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { Icon } from './ui'
import './landing.css'

const registerSize = 1_000_000
const rollDuration = 800
const reducedMotion = '(prefers-reduced-motion: reduce)'
const wheelDigits = '01234567890'
const wheelOffset = (position: number) => 'translateY(' + (-100 * (position % 10) / wheelDigits.length) + '%)'

function carryPosition(rightWheel: number) {
  // The carry engages as the neighboring wheel rolls off 9 toward 0.
  const engagement = Math.max(0, rightWheel % 10 - 9)
  return Math.floor(rightWheel / 10) + engagement * (0.35 + 0.65 * engagement)
}

export function Landing({ onStart }: { onStart: () => void }) {
  const [reading] = useState(() => Math.floor(Math.random() * registerSize))
  const [starting, setStarting] = useState(() => !window.matchMedia(reducedMotion).matches)
  const digits = String(reading).padStart(6, '0')
  const wheels = useRef<Array<HTMLDivElement | null>>([])

  useEffect(() => {
    if (starting) {
      const preference = window.matchMedia(reducedMotion)
      const skipStartup = () => { if (preference.matches) setStarting(false) }
      preference.addEventListener('change', skipStartup)
      skipStartup()
      return () => preference.removeEventListener('change', skipStartup)
    }
    const preference = window.matchMedia(reducedMotion)
    const startedAt = performance.now()
    let frame = 0
    let timer = 0

    function paint(now: number) {
      const distance = (now - startedAt) / rollDuration
      let position = (reading + (preference.matches ? Math.floor(distance) : distance)) % registerSize
      for (let index = wheels.current.length - 1; index >= 0; index--) {
        const wheel = wheels.current[index]
        const transform = wheelOffset(position)
        if (wheel && wheel.style.transform !== transform) wheel.style.transform = transform
        position = carryPosition(position)
      }
    }

    function animate(now: number) {
      paint(now)
      frame = window.requestAnimationFrame(animate)
    }

    function schedule() {
      window.cancelAnimationFrame(frame)
      window.clearInterval(timer)
      if (preference.matches) {
        paint(performance.now())
        timer = window.setInterval(() => paint(performance.now()), rollDuration)
      } else {
        frame = window.requestAnimationFrame(animate)
      }
    }

    schedule()
    preference.addEventListener('change', schedule)
    return () => {
      window.cancelAnimationFrame(frame)
      window.clearInterval(timer)
      preference.removeEventListener('change', schedule)
    }
  }, [reading, starting])

  return <main className="landing">
    <header className="landing-brand">
      <span className="landing-logo"><Icon name="meter" /></span>
      <h1>Watt’s the Meter?</h1>
    </header>
    <div className="landing-entry">
      <div className="landing-viewfinder" aria-hidden="true">
        <i className="landing-corner" /><i className="landing-corner" />
        <i className="landing-corner" /><i className="landing-corner" />
        <div className="landing-register">
          {Array.from(digits, (digit, index) => {
            if (starting) {
              const steps = 4 + index
              const symbols = ['–', ...Array.from({ length: steps + 1 }, (_, step) => (Number(digit) + 10 - steps + step) % 10)]
              const style = {
                '--intro-stop': -(100 * (symbols.length - 1) / symbols.length) + '%',
                animationDuration: 680 + steps * 48 + 'ms',
                animationDelay: 80 + index * 90 + 'ms',
              } as CSSProperties
              return <div className="landing-reel" key={index}>
                <div className="landing-strip intro" style={style}
                  onAnimationEnd={index === digits.length - 1 ? () => setStarting(false) : undefined}>
                  {symbols.map((symbol, position) => <span key={position}>{symbol}</span>)}
                </div>
              </div>
            }

            return <div className="landing-reel" key={index}>
              <div className="landing-strip counting" style={{ transform: wheelOffset(Number(digit)) }}
                ref={wheel => { wheels.current[index] = wheel }}>
                {Array.from(wheelDigits, (symbol, position) => <span key={position}>{symbol}</span>)}
              </div>
            </div>
          })}
        </div>
      </div>
      <button className="landing-start" type="button" onClick={onStart}>
        Start scanning
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12h15m-6-6 6 6-6 6" /></svg>
      </button>
    </div>
  </main>
}
