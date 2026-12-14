import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointer } from 'react'
import { initialBox, type Box, type Result } from './domain'
import { message } from './api'

const edges = {nw:'top left', n:'top', ne:'top right', e:'right', se:'bottom right', s:'bottom', sw:'bottom left', w:'left'}
type Edge = keyof typeof edges | 'move'
type Point = {x:number; y:number}
const clamp = (v:number, lo:number, hi:number) => Math.max(lo, Math.min(hi,v))
function shift([l,t,r,b]:Box, [w,h]:number[], edge:Edge, dx:number, dy:number):Box {
  if (edge === 'move') {
    dx = clamp(dx,-l,w-r); dy = clamp(dy,-t,h-b)
    return [l+dx,t+dy,r+dx,b+dy]
  }
  return [edge.includes('w') ? clamp(l+dx,0,r-1) : l, edge.includes('n') ? clamp(t+dy,0,b-1) : t,
    edge.includes('e') ? clamp(r+dx,l+1,w) : r, edge.includes('s') ? clamp(b+dy,t+1,h) : b]
}

export function CropEditor({result, read, accept, lock, manualEdits}: {
  result:Result; manualEdits?: boolean; read:(box:Box)=>Promise<Result>; accept:(next:Result)=>void; lock:(pending:boolean)=>void
}) {
  const centered = useRef(false)
  const original = useRef(initialBox(result))
  const [box,setBox] = useState<Box>(original.current), current = useRef(box)
  const [zoom,setZoom] = useState(1), scale = useRef(1)
  const frame = useRef<HTMLDivElement>(null), stage = useRef<HTMLDivElement>(null)
  const pointers = useRef(new Map<number,Point>())
  const drag = useRef<{start:Point; box:Box; edge:Edge|'pan'; scroll:Point}|null>(null)
  const pinch = useRef<{distance:number; zoom:number; anchor:Point}|null>(null)
  const anchor = useRef<{point:Point; local:Point}|null>(null)
  const changed = useRef(false), revision = useRef(0), queue = useRef(Promise.resolve())
  const timer = useRef<ReturnType<typeof setTimeout>>(), [status,setStatus] = useState('')
  const [w,h] = result.size
  const [l,t,r,b] = box
  useEffect(() => () => { clearTimeout(timer.current); revision.current++; lock(false) },[lock])
  function edit(next:Box) {
    if (next.every((v,i)=>v===current.current[i])) return
    clearTimeout(timer.current); revision.current++; changed.current=true
    current.current=next; setBox(next); lock(true); setStatus('Crop adjusted')
  }
  function refresh(delay:number) {
    clearTimeout(timer.current); changed.current=false
    const version=++revision.current, selected=current.current
    lock(true); setStatus('Waiting to read…')
    timer.current=setTimeout(()=>{
      queue.current=queue.current.then(async()=>{
        if(version!==revision.current) return
        setStatus('Reading crop…')
        try {
          const next=await read(selected)
          if(version===revision.current) { accept(next); setStatus(manualEdits ? 'Manual edits kept.' : next.digits ? 'Reading updated.' : 'Digits unclear. Enter the reading.') }
        } catch(error) { if(version===revision.current) setStatus(message(error)) }
        finally { if(version===revision.current) lock(false) }
      })
    },delay)
  }
  function zoomAt(next:number,point:Point,local?:Point) {
    const bounds=stage.current!.getBoundingClientRect()
    const target=clamp(next,1,8)
    anchor.current={point,local:local ?? {x:(point.x-bounds.left)/bounds.width,y:(point.y-bounds.top)/bounds.height}}
    scale.current=target; setZoom(target)
    if(target===zoom) align()
  }
  function align() {
    if(!anchor.current) return
    const {point,local}=anchor.current, bounds=stage.current!.getBoundingClientRect()
    frame.current!.scrollBy(bounds.left+local.x*bounds.width-point.x,bounds.top+local.y*bounds.height-point.y)
    anchor.current=null
  }
  useLayoutEffect(align,[zoom])
  useEffect(()=>{
    const el=frame.current!
    function wheel(e:WheelEvent) {
      if(!e.ctrlKey) return
      e.preventDefault()
      zoomAt(scale.current*Math.exp(-clamp(e.deltaY*(e.deltaMode===1?16:1),-180,180)*.006),{x:e.clientX,y:e.clientY})
    }
    el.addEventListener('wheel',wheel,{passive:false})
    return ()=>el.removeEventListener('wheel',wheel)
  },[zoom])
  function initializeView() {
    if (centered.current) return
    centered.current = true
    if (scale.current !== 1) return

    const viewport = frame.current!, image = stage.current!
    const bounds = viewport.getBoundingClientRect()
    const cropWidth = (r - l) / w * image.offsetWidth
    const cropHeight = (b - t) / h * image.offsetHeight
    // Allow room for handles and the surrounding register before magnifying.
    const initialZoom = result.box && cropWidth > 0 && cropHeight > 0
      ? clamp(Math.min(viewport.clientWidth / cropWidth, viewport.clientHeight / cropHeight) * 0.75, 1, 1.5)
      : 1
    zoomAt(initialZoom, {
      x: bounds.left + viewport.clientWidth / 2,
      y: bounds.top + viewport.clientHeight / 2,
    }, { x: (l + r) / (2 * w), y: (t + b) / (2 * h) })
  }

  function centerZoom(by:number) {
    const bounds=frame.current!.getBoundingClientRect()
    zoomAt(scale.current*by,{x:bounds.left+bounds.width/2,y:bounds.top+bounds.height/2})
  }
  function pair() {
    const [a,b]=Array.from(pointers.current.values())
    return {distance:Math.max(1,Math.hypot(a.x-b.x,a.y-b.y)), point:{x:(a.x+b.x)/2,y:(a.y+b.y)/2}}
  }
  function down(e:ReactPointer<HTMLDivElement>) {
    if(e.button!==0) return
    const p={x:e.clientX,y:e.clientY}, el=frame.current!
    pointers.current.set(e.pointerId,p); e.currentTarget.setPointerCapture(e.pointerId)
    if(pointers.current.size===2) {
      const {distance,point}=pair(), bounds=stage.current!.getBoundingClientRect()
      pinch.current={distance,zoom:scale.current,anchor:{x:(point.x-bounds.left)/bounds.width,y:(point.y-bounds.top)/bounds.height}}
      drag.current=null
    } else if(pointers.current.size===1) {
      const hit=(e.target as HTMLElement).closest<HTMLElement>('[data-edge]')
      drag.current={start:p,box:current.current,edge:hit?.dataset.edge as Edge || 'pan',scroll:{x:el.scrollLeft,y:el.scrollTop}}
    }
  }
  function move(e:ReactPointer<HTMLDivElement>) {
    if(!pointers.current.has(e.pointerId)) return
    pointers.current.set(e.pointerId,{x:e.clientX,y:e.clientY})
    if(pinch.current && pointers.current.size>=2) {
      const {distance,point}=pair()
      zoomAt(pinch.current.zoom*distance/pinch.current.distance,point,pinch.current.anchor)
    } else if(drag.current) {
      const {edge,box,start,scroll}=drag.current, dx=e.clientX-start.x, dy=e.clientY-start.y
      if(edge==='pan') frame.current!.scrollTo(scroll.x-dx,scroll.y-dy)
      else {
        const bounds=stage.current!.getBoundingClientRect()
        edit(shift(box,result.size,edge,Math.round(dx*w/bounds.width),Math.round(dy*h/bounds.height)))
      }
    }
  }
  function end(e:ReactPointer<HTMLDivElement>) {
    if(!pointers.current.delete(e.pointerId)) return
    drag.current=null; pinch.current=null
    if(!pointers.current.size && changed.current) refresh(500)
  }
  return <section className="crop-console">
    <header><h2>Register crop</h2><div className="zoom-keys">
      <button aria-label="Zoom out" disabled={zoom<=1} onClick={()=>centerZoom(1/1.4)}>−</button>
      <output>{Math.round(zoom*100)}%</output>
      <button aria-label="Zoom in" disabled={zoom>=8} onClick={()=>centerZoom(1.4)}>+</button></div></header>
    <div className="crop-viewport" ref={frame} aria-label="Edit register crop">
      <div className="crop-stage" ref={stage} style={{width:zoom*100+'%'}}
        onPointerDown={down} onPointerMove={move} onPointerUp={end} onLostPointerCapture={end} onPointerCancel={end}
        onKeyDown={e=>{
          const edge=(e.target as HTMLElement).dataset.edge as Edge
          if(!edge || !['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) return
          e.preventDefault()
          const step=e.shiftKey?10:1
          edit(shift(current.current,result.size,edge,step*(Number(e.key==='ArrowRight')-Number(e.key==='ArrowLeft')),
            step*(Number(e.key==='ArrowDown')-Number(e.key==='ArrowUp'))))
          if(changed.current) refresh(500)
        }}>
        <img src={result.photo} alt="Original meter photo" draggable={false} onLoad={initializeView}/>
        <div className="crop-box" data-edge="move" tabIndex={0} role="group" aria-label="Move crop with arrow keys"
          style={{left:l/w*100+'%',top:t/h*100+'%',width:(r-l)/w*100+'%',height:(b-t)/h*100+'%'}}>
          {Object.entries(edges).map(([edge,label])=><button key={edge} className="crop-handle" data-edge={edge} aria-label={'Resize from '+label}/>)}
        </div>
      </div>
    </div>
    <div className="crop-actions"><button className="text-button" onClick={()=>{edit(original.current); refresh(0)}}>Reset crop</button>
      <button className="text-button" onClick={()=>refresh(0)}>Refresh reading</button></div>
    <p className="crop-status" role="status">{status}</p>
  </section>
}
