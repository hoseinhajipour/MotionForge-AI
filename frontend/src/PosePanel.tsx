import { useState } from "react";

export type PoseKey = { frame: number; joint: string; degrees: number[] };
export type Limits = Record<string, number[][]>;
type Clip = { canonical_joints: string[]; body_rotations: number[][][] };

export function poseAt(clip: Clip, frame: number, keys: PoseKey[], limits: Limits) {
  const row = clip.body_rotations[frame];
  if (!row || !keys.length) return row;
  const result = row.slice();
  const groups = new Map<string, PoseKey[]>();
  for (const key of keys) {
    if (!groups.has(key.joint)) groups.set(key.joint, []);
    groups.get(key.joint)!.push(key);
  }
  groups.forEach((points, name) => {
    const j = clip.canonical_joints.indexOf(name);
    if (j < 0 || !limits[name]) return;
    const a = points.filter(p => p.frame <= frame).pop() ?? points[0];
    const b = points.find(p => p.frame >= frame) ?? points[points.length - 1];
    const t = a === b ? 0 : (frame-a.frame)/(b.frame-a.frame);
    result[j] = a.degrees.map((_, axis) => {
      const delta = (p: PoseKey) => p.degrees[axis] - clip.body_rotations[p.frame][j][axis]*180/Math.PI;
      const [min, max] = limits[name][axis];
      const value = row[j][axis]*180/Math.PI + (1-t)*delta(a) + t*delta(b);
      return Math.max(min, Math.min(max, value))*Math.PI/180;
    });
  });
  return result;
}

export function PosePanel({ names, limits, frame, row, keys, change, seek, save, busy }: {
  names: string[]; limits: Limits; frame: number; row: number[][];
  keys: PoseKey[]; change: (keys: PoseKey[]) => void; seek: (f: number) => void;
  save: () => void; busy: boolean;
}) {
  const [selected, select] = useState("head");
  const joint = names.includes(selected) ? selected : names.find(Boolean);
  if (!joint || !limits[joint] || !row) return <small>Waiting for a mapped rig…</small>;
  const values = limits[joint].map(([min,max], i) =>
    Math.min(max, Math.max(min, row[names.indexOf(joint)][i]*180/Math.PI)));
  const others = keys.filter(k => k.frame !== frame || k.joint !== joint);
  function put(degrees: number[]) {
    change([...others, { joint: joint!, frame, degrees }].sort((a,b) => a.frame-b.frame));
  }
  return <fieldset className="pose-panel" disabled={busy}>
    <select aria-label="Joint" value={joint} onChange={e => select(e.target.value)}>
      {names.filter(Boolean).map(n => <option key={n} value={n}>{n.replace(/_/g," ")}</option>)}
    </select>
    {values.map((v,i) => <label key={i}>{"XYZ"[i]}
      <input type="range" min={limits[joint][i][0]} max={limits[joint][i][1]} step={1} value={v}
        onChange={e => put(values.map((x,k) => i === k ? Number(e.target.value) : x))}/>
      <output>{Math.round(v)}°</output></label>)}
    <div><button onClick={() => put(values)}>Key pose</button>
    <button disabled={keys.length === others.length} onClick={() => change(others)}>Remove key</button>
    <button disabled={!keys.length} onClick={() => change([])}>Reset</button></div>
    <div className="pose-keys">{keys.filter(k => k.joint === joint).map(k =>
      <button key={k.frame} onClick={() => seek(k.frame)}>◆ {k.frame}</button>)}</div>
    <small>One key offsets the whole clip. Add keys to blend corrections between frames.</small>
    <button className="pose-save" disabled={!keys.length} onClick={save}>Save a copy · {keys.length} keys</button>
  </fieldset>;
}

