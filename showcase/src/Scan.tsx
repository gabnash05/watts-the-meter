import { useEffect, useRef, useState } from 'react'
import type { Source } from './api'
import { Icon, Notice } from './ui'

export function Scan({ ready, busy, preview, onRead }: { preview?: string; ready: boolean; busy: boolean; onRead: (source: Source) => void }) {
  const cameraFile = useRef<HTMLInputElement>(null), upload = useRef<HTMLInputElement>(null)
  const video = useRef<HTMLVideoElement>(null), stream = useRef<MediaStream | null>(null)
  const active = useRef(true)
  const [camera, setCamera] = useState(false), [starting, setStarting] = useState(false)
  const [error, setError] = useState('')

  function stop() {
    stream.current?.getTracks().forEach(track => track.stop())
    stream.current = null
  }
  useEffect(() => {
    active.current = true
    return () => { active.current = false; stop() }
  }, [])

  async function takePhoto() {
    setError('')
    if (camera) {
      const view = video.current!
      if (!view.videoWidth || !view.videoHeight) return
      const canvas = document.createElement('canvas')
      canvas.width = view.videoWidth
      canvas.height = view.videoHeight
      const context = canvas.getContext('2d')
      if (!context) { setError('Couldn’t capture the photo. Upload one instead.'); return }
      context.drawImage(view, 0, 0)
      canvas.toBlob(blob => {
        if (!blob || !active.current) return
        stop()
        setCamera(false)
        onRead({ file: new File([blob], 'meter.jpg', { type: 'image/jpeg' }) })
      }, 'image/jpeg', 0.93)
      return
    }
    if (!navigator.mediaDevices?.getUserMedia || matchMedia('(pointer: coarse)').matches) {
      cameraFile.current?.click()
      return
    }
    setStarting(true)
    try {
      const live = await navigator.mediaDevices.getUserMedia({ video: {
        facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1440 },
      }, audio: false })
      if (!active.current) { live.getTracks().forEach(track => track.stop()); return }
      if (!video.current) { live.getTracks().forEach(track => track.stop()); return }
      stream.current = live
      video.current.srcObject = live
      await video.current.play()
      if (active.current) setCamera(true)
    } catch {
      stop()
      if (active.current) setError('Camera unavailable. Upload a photo.')
    } finally {
      if (active.current) setStarting(false)
    }
  }

  return <section className="screen-grid">
    <div className="camera-frame" onDragOver={event => { if (ready) event.preventDefault() }} onDrop={event => {
      event.preventDefault()
      const file = event.dataTransfer.files[0]
      if (ready && file) { stop(); setCamera(false); onRead({ file }) }
    }}>
      <div className="camera-photo">
        <video ref={video} playsInline muted hidden={!camera} aria-label="Camera view" />
        {!camera && <div className="viewfinder-idle" aria-hidden="true"><span className="idle-register">{Array.from({ length: 6 }, (_, i) => <i key={i}>–</i>)}</span></div>}
        <div className="brackets" aria-hidden="true"><i /><i /><i /><i /></div>
        {busy && <div className="busy-panel" role="status">
          {preview && <img src={preview} alt="Selected meter" style={{ position: 'absolute', width: '100%', height: '100%', objectFit: 'contain' }} />}
          <span style={{ position: 'relative', background: 'var(--bezel)' }}>Reading meter…</span>
        </div>}
      </div>
    </div>
    <div className="stack">
      {error && <Notice error>{error}</Notice>}
      <div className="capture-actions">
        <button className="btn primary" disabled={!ready || starting} onClick={takePhoto}>
          <Icon name="camera" />{starting ? 'Opening camera…' : 'Take photo'}
        </button>
        <button className="btn" disabled={!ready || starting} onClick={() => upload.current?.click()}>
          <Icon name="upload" />Upload photo
        </button>
        {[{ ref: cameraFile, capture: 'environment' as const }, { ref: upload }].map(({ ref, capture }) =>
          <input key={capture ?? 'upload'} ref={ref} hidden type="file" accept="image/jpeg,image/png,image/webp"
            capture={capture} onChange={event => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (file) { stop(); setCamera(false); onRead({ file }) }
            }} />)}
      </div>
    </div>
  </section>
}
