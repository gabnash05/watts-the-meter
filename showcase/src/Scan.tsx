import { useEffect, useRef, useState } from 'react'
import { ChoiceField } from './Fields'
import { message, readLiveFrame, type Source } from './api'
import { Icon, Notice, Sheet, UtilitySwitch } from './ui'

import { names, type Result, type TestPhoto, type Utility } from './domain'
import type { ReactNode } from 'react'

type LiveReading = { file: File; result: Result; stable: boolean }

function testPhotoLabel(photo: TestPhoto) {
  const type = photo.utility === 'electricity' && photo.displayType
    ? (photo.displayType === 'rolling' ? 'Rolling electricity' : 'LCD electricity')
    : names[photo.utility]
  return `${type} · ${photo.id}`
}

export function Scan({ ready, busy, preview, utility, onUtility, location, onRead, onRetry, onReviewLive, testPhotos, onTestPhoto }: {
  preview?: string; ready: boolean; busy: boolean; utility: Utility; onUtility: (value: Utility) => void
  location: ReactNode; onRead: (source: Source) => void; onRetry?: () => void
  onReviewLive: (file: File, prediction: Result) => void
  testPhotos?: TestPhoto[]; onTestPhoto: (photo: TestPhoto) => void
}) {
  const cameraFile = useRef<HTMLInputElement>(null), upload = useRef<HTMLInputElement>(null)
  const video = useRef<HTMLVideoElement>(null), stream = useRef<MediaStream | null>(null)
  const active = useRef(true)
  const [camera, setCamera] = useState(false), [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const [sample, setSample] = useState('')
  const [viewPhoto, setViewPhoto] = useState<string>()
  const selectedPhoto = testPhotos?.find(photo => photo.id === sample)
  const [live, setLive] = useState(false)
  const [reading, setReading] = useState<LiveReading>()
  const [liveError, setLiveError] = useState('')
  const secureCamera = window.isSecureContext && !!navigator.mediaDevices?.getUserMedia

  function stop() {
    stream.current?.getTracks().forEach(track => track.stop())
    stream.current = null
  }
  useEffect(() => {
    active.current = true
    return () => { active.current = false; stop() }
  }, [])

  useEffect(() => {
    if (!camera || !live || !ready) return
    const controller = new AbortController()
    const canvas = document.createElement('canvas')
    const context = canvas.getContext('2d')
    let timer: ReturnType<typeof setTimeout>
    let previousDigits: string | null = null

    async function sample() {
      const view = video.current
      try {
        if (!context) throw new Error('Canvas unavailable')
        if (document.hidden || !view || view.readyState < 2 || !view.videoWidth || !view.videoHeight) {
          previousDigits = null
          setReading(undefined)
          return
        }
        const ratio = Math.min(1, 1600 / Math.max(view.videoWidth, view.videoHeight))
        canvas.width = Math.round(view.videoWidth * ratio)
        canvas.height = Math.round(view.videoHeight * ratio)
        context.drawImage(view, 0, 0, canvas.width, canvas.height)
        const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.86))
        if (!blob || controller.signal.aborted) return
        const file = new File([blob], 'live-meter.jpg', { type: 'image/jpeg' })
        const result = await readLiveFrame(file, utility, controller.signal)
        if (controller.signal.aborted || document.hidden) return
        const digits = result.box ? result.digits : null
        setReading(result.box ? { file, result, stable: !!digits && digits === previousDigits } : undefined)
        previousDigits = digits
        setLiveError('')
      } catch (problem) {
        if (controller.signal.aborted) return
        previousDigits = null
        setReading(undefined)
        setLiveError(message(problem))
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(sample, 850)
      }
    }
    function clearHiddenReading() {
      if (document.hidden) { previousDigits = null; setReading(undefined) }
    }
    document.addEventListener('visibilitychange', clearHiddenReading)
    void sample()
    return () => {
      controller.abort()
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', clearHiddenReading)
    }
  }, [camera, live, ready, utility])

  function closeCamera() {
    stop()
    setCamera(false); setLive(false); setReading(undefined); setLiveError('')
  }

  function openReview() {
    if (!reading?.result.digits) return
    closeCamera()
    onReviewLive(reading.file, reading.result)
  }

  async function startCamera(liveMode: boolean) {
    setError('')
    setReading(undefined); setLiveError('')
    if (camera) { setLive(liveMode); return }
    setStarting(true)
    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: {
        facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1440 },
      }, audio: false })
      if (!active.current || !video.current) { media.getTracks().forEach(track => track.stop()); return }
      stream.current = media
      video.current.srcObject = media
      await video.current.play()
      if (active.current) { setCamera(true); setLive(liveMode) }
    } catch {
      stop()
      if (active.current) setError('Camera unavailable. Take or upload a photo instead.')
    } finally {
      if (active.current) setStarting(false)
    }
  }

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
        closeCamera()
        onRead({ file: new File([blob], 'meter.jpg', { type: 'image/jpeg' }) })
      }, 'image/jpeg', 0.93)
      return
    }
    if (!navigator.mediaDevices?.getUserMedia || matchMedia('(pointer: coarse)').matches) {
      cameraFile.current?.click()
      return
    }
    await startCamera(false)
  }

  const box = reading?.result.box
  const size = reading?.result.size
  const digits = reading?.result.digits

  return <section className={testPhotos?.length ? "screen-grid scan-with-dev" : "screen-grid"}>
    <div className="camera-frame" onDragOver={event => { if (ready) event.preventDefault() }} onDrop={event => {
      event.preventDefault()
      const file = event.dataTransfer.files[0]
      if (ready && file) { closeCamera(); onRead({ file }) }
    }}>
      <div className="camera-photo">
        <video ref={video} playsInline muted hidden={!camera} aria-label="Camera view" />
        {!camera && <div className="viewfinder-idle" aria-hidden="true"><span className="idle-register">{Array.from({ length: 6 }, (_, i) => <i key={i}>–</i>)}</span></div>}
        {preview && !camera && <img className="scan-photo-preview" src={preview} alt="Selected meter" />}
        {!live && <div className="brackets" aria-hidden="true"><i /><i /><i /><i /></div>}
        {live && box && size && <svg className="live-box" aria-hidden="true" viewBox={'0 0 ' + size.join(' ')}
          preserveAspectRatio="xMidYMid meet">
          <rect x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]}
            vectorEffect="non-scaling-stroke" className={reading?.stable ? 'stable' : undefined}/>
        </svg>}
        {busy && <div className="busy-panel scan-progress" role="status">Reading meter…</div>}
      </div>
      {camera && live && <div className="live-reading-strip">
        <strong className="mono" aria-label="Predicted digits"><span key={digits} className="live-digits">{digits || '—'}</span></strong>
        <span role="status">{liveError || (reading?.stable ? 'Reading stable' : digits ? 'Checking reading…'
          : box ? 'Reading digits…' : 'Point at the meter register')}</span>
      </div>}
    </div>
    <div className="stack">
      <UtilitySwitch value={utility} onChange={onUtility} disabled={busy || live}/>
      {location}
      {onRetry && <button className="btn primary" disabled={!ready} onClick={onRetry}>Retry photo</button>}
      {error && <Notice error>{error}</Notice>}
      <div className="capture-actions">
        {camera && live ? <>
          <button className="btn primary" disabled={!digits || !ready} onClick={openReview}>Review reading</button>
          <button className="btn" onClick={closeCamera}>Stop live scan</button>
        </> : <>
          {secureCamera && <button className="btn primary" disabled={!ready || starting} onClick={() => void startCamera(true)}>
            <Icon name="camera" />{starting ? 'Opening camera…' : 'Live scan'}
          </button>}
          <button className={secureCamera ? 'btn' : 'btn primary'} disabled={!ready || starting} onClick={takePhoto}>
            <Icon name="camera" />Take photo
          </button>
          {!secureCamera && <p className="help">Live scan needs a secure camera connection. You can still take or upload a photo.</p>}
        </>}
        <button className="btn" disabled={!ready || starting} onClick={() => upload.current?.click()}>
          <Icon name="upload" />Upload photo
        </button>
        {[{ ref: cameraFile, capture: 'environment' as const }, { ref: upload }].map(({ ref, capture }) =>
          <input key={capture ?? 'upload'} ref={ref} hidden type="file" accept="image/jpeg,image/png,image/webp"
            capture={capture} onChange={event => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (file) { closeCamera(); onRead({ file }) }
            }} />)}
      </div>
    </div>
    {!!testPhotos?.length && <aside className="dev-panel stack" aria-label="Dev mode test photos">
      <span className="dev-label">Dev mode</span>
      <details>
          <summary>Test photos</summary>
          <div className="stack">
            <ChoiceField label="Validation photo" value={sample} disabled={!ready || starting}
              placeholder="Choose a photo"
              options={testPhotos.map(photo => ({ value: photo.id, label: testPhotoLabel(photo) }))}
              onChange={setSample}
              renderPreview={(id, dismiss) => <button type="button" className="sample-thumbnail"
                aria-label="View sample photo full screen" onClick={() => { dismiss(); setViewPhoto(id) }}>
                <img key={id} src={'/api/sample/' + encodeURIComponent(id)} alt="" />
              </button>} />
            {selectedPhoto && <button type="button" className="text-button self-start"
              onClick={() => setViewPhoto(selectedPhoto.id)}>View photo</button>}
            <button className="btn" disabled={!selectedPhoto || !ready || starting} onClick={() => {
              if (!selectedPhoto) return
              closeCamera()
              onTestPhoto(selectedPhoto)
            }}>Read test photo</button>
          </div>
      </details>
    </aside>}
    {viewPhoto && <Sheet title="Sample photo" className="image-viewer" onClose={() => setViewPhoto(undefined)}>
      <img src={'/api/sample/' + encodeURIComponent(viewPhoto) + '?size=full'} alt={viewPhoto}/>
    </Sheet>}
  </section>
}
