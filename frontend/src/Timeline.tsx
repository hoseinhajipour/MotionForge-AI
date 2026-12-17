import { useMemo, useState } from "react";
import { ChevronFirst, ChevronLast, ChevronLeft, ChevronRight, Play, Pause, Repeat, Activity, Plus, X } from "lucide-react";
import type { Motion } from "./App";
import type { PoseKey } from "./PosePanel";

export type TimelineSegment = { start: number; end: number; prompt: string };

export function Timeline({ motion, frame, playing, toggle, seek, loop, repeat, keys, segments, setSegments, span }: {
  motion: Motion | null; frame: number; playing: boolean; toggle: () => void;
  seek: (n:number) => void; loop: boolean; repeat: () => void; keys: PoseKey[];
  segments: TimelineSegment[]; setSegments: (next: TimelineSegment[]) => void; span: number;
}) {
  const end = Math.max(0, (motion?.frame_count ?? 1)-1);
  const [selected, setSelected] = useState(-1);
  const total = Math.max(1, span, ...segments.map(item => item.end), motion?.duration ?? 0);
  const energy = useMemo(() => {
    if (!motion) return [];
    const buckets = Array(108).fill(0);
    const {body_rotations: body, facial_weights: face, root_translation: root} = motion;
    for (let i=1; i<body.length; i++) {
      let sum=0;
      body[i].forEach((v,j) => {
        for(let k=0;k<3;k++) sum += 1-Math.cos(v[k]-body[i-1][j][k]);
      });
      face[i]?.forEach((v,j) => sum += (v-face[i-1][j])**2);
      root[i].forEach((v,j) => sum += (v-root[i-1][j])**2);
      const from=Math.floor((i-1)*108/end), to=Math.ceil(i*108/end);
      for(let j=from;j<to;j++) buckets[j]=Math.max(buckets[j],Math.sqrt(sum));
    }
    const peak=Math.max(0.001,...buckets);
    return buckets.map(v => 2+v/peak*25);
  },[motion,end]);
  const pct=frame/Math.max(1,end)*100;
  const seconds = frame/(motion?.fps ?? 1);
  function update(index: number, patch: Partial<TimelineSegment>) {
    setSegments(segments.map((item, i) => i === index ? { ...item, ...patch } : item));
  }
  function addSegment() {
    const start = Math.max(0, Math.min(total - 0.2, seconds));
    const item: TimelineSegment = { start: Number(start.toFixed(2)), end: Number((start + 2).toFixed(2)), prompt: "" };
    setSegments([...segments, item]);
    setSelected(segments.length);
  }
  function removeSegment(index: number) {
    setSegments(segments.filter((_, i) => i !== index));
    setSelected(-1);
  }
  const current = selected >= 0 ? segments[selected] : undefined;
  return <section className="timeline" aria-label="Playback timeline">
    <div className="transport">
      <div className="timecode">{(frame/(motion?.fps ?? 1)).toFixed(2)}s <span>/ {motion?.duration.toFixed(2) ?? "0.00"}s</span></div>
      <div className="transport-tools">
        <button title="First frame" disabled={!frame} onClick={()=>seek(0)}><ChevronFirst/></button>
        <button title="Previous frame (←)" disabled={!frame} onClick={()=>seek(frame-1)}><ChevronLeft/></button>
        <button title={playing?"Pause (Space)":"Play (Space)"} className="play" disabled={!motion} onClick={toggle}>{playing?<Pause/>:<Play/>}</button>
        <button title="Next frame (→)" disabled={frame>=end} onClick={()=>seek(frame+1)}><ChevronRight/></button>
        <button title="Last frame" disabled={frame>=end} onClick={()=>seek(end)}><ChevronLast/></button>
        <button title="Repeat playback" aria-pressed={loop} onClick={repeat}><Repeat/></button>
      </div>
      <span className="frameno">Frame {frame} / {end}</span>
    </div>
    <div className="ruler">{Array.from({length:6},(_,i)=><span key={i}>{(total*i/5).toFixed(1)}s</span>)}</div>
    <div className="wave">
      {motion ? <>{energy.map((h,i)=><i key={i} style={{height:h,opacity:i/108*100<=pct?1:.48}}/>)}
        <b style={{left:pct+"%"}}/>
        {keys.map(k=><em key={k.joint+k.frame} style={{left:k.frame/Math.max(1,end)*100+"%"}}/>)}</>
        : <span><Activity/> Generate or load an animation to begin</span>}
      <input type="range" min={0} max={end} value={frame} disabled={!motion} aria-label="Seek frame" onChange={e=>seek(Number(e.target.value))}/>
    </div>
    <div className="segments">
      <div className="segments-head">
        <span className="panel-heading">Prompt timeline</span>
        <button title="Add a prompt segment" onClick={addSegment}><Plus/>Add segment</button>
      </div>
      <div className="segment-track">
        {segments.map((item, i) => (
          <div key={i} role="button" tabIndex={0}
            className={i === selected ? "segment active" : "segment"}
            style={{left:`${Math.min(100, item.start/total*100)}%`, width:`${Math.max(2, (item.end-item.start)/total*100)}%`}}
            title={item.prompt || "Untitled segment"}
            onClick={()=>setSelected(i === selected ? -1 : i)}
            onKeyDown={e=>{if(e.key==="Enter") setSelected(i === selected ? -1 : i);}}>
            <span dir="auto">{item.prompt || "…"}</span>
            <button title="Remove segment" onClick={e=>{e.stopPropagation(); removeSegment(i);}}><X/></button>
          </div>
        ))}
        <b style={{left:pct+"%"}}/>
      </div>
      {current ? <div className="segment-edit">
        <input aria-label="Segment prompt" dir="auto" placeholder="Describe the motion for this time range…"
          value={current.prompt} onChange={e=>update(selected,{prompt:e.target.value})}/>
        <label>Start (s)<input type="number" min={0} step={0.1} value={current.start}
          onChange={e=>update(selected,{start:Math.max(0, Math.min(Number(e.target.value)||0, current.end-0.1))})}/></label>
        <label>End (s)<input type="number" min={0} step={0.1} value={current.end}
          onChange={e=>update(selected,{end:Math.max(current.start+0.1, Number(e.target.value)||0)})}/></label>
      </div> : <small>Add segments to play a different prompt in each time window. Overlapping segments blend smoothly.</small>}
    </div>
  </section>;
}
