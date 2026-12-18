import type {Motion} from "./App";
import {useState} from "react";
import {Bone,Search} from "lucide-react";
import {defaults,detect,joints,keyFor,profileFor,resolve,type Profile} from "./rig";

export function RigManager({motion,frame,capture,target,parents,id,list,profile,update,visible,show}:{
 motion:Motion|null;frame:number;capture:(side:string)=>number[]|undefined;target:React.ReactNode;parents:Record<string,string>;id:string;list:string[];profile:Profile;update:(p:Profile)=>void;visible:boolean;show:(v:boolean)=>void
}){
 const [query,filter]=useState(""),[missing,onlyMissing]=useState(false),[notice,notify]=useState("");
 const mapping=resolve(list,profile.manual,parents);
 const count=Object.keys(mapping).length;
 const required=["hips","spine","head",...["left","right"].flatMap(s=>["upper_arm","forearm","hand","upper_leg","lower_leg","foot"].map(k=>s+"_"+k))];
 const gaps=required.filter(k=>!mapping[k]);
 const edit=(p:Profile)=>{update(p);notify("Preview · unsaved changes")};
 const label=(k:string)=>k.replace(/_/g," ");
 const matches=joints.filter(k=>(!missing||!mapping[k])&&(label(k)+" "+(mapping[k]||"")).toLowerCase().includes(query.toLowerCase()));
 if(!id||!list.length)return <div className="settings">{target}Select a skinned character to map its skeleton.</div>;
 return <div className="settings rig-manager">
   {target}
   <h2><Bone/> {detect(list)}</h2>
   <div className="rig-stats"><span>{list.length} bones</span><strong>{count} / {joints.length} mapped</strong></div>
   <progress max={joints.length} value={count}/>
   <small>{gaps.length?"Check "+gaps.map(label).join(", "):"Core body mapped · remaining slots optional"}</small>
   <label><input type="checkbox" checked={visible} onChange={e=>show(e.target.checked)}/> Show skeleton</label>
   <label><input type="checkbox" checked={profile.align} onChange={e=>edit({...profile,align:e.target.checked})}/> Correct rest pose & axes</label>
   <label>Stride scale <input type="range" min=".25" max="2" step=".05" value={profile.scale} onChange={e=>edit({...profile,scale:+e.target.value})}/>{profile.scale.toFixed(2)}×</label>
   <details className="ik-tools" open>
    <summary>IK &amp; twist</summary>
    <label><input type="checkbox" checked={profile.feet!==false} onChange={e=>edit({...profile,feet:e.target.checked})}/> Foot planting</label>
    <label>Lock <input type="range" min="0" max="1" step=".05" value={profile.lock??1} onChange={e=>edit({...profile,lock:+e.target.value})}/>{Math.round(100*(profile.lock??1))}%</label>
    <label><input type="checkbox" checked={profile.twist!==false} onChange={e=>edit({...profile,twist:e.target.checked})}/> Twist bones</label>
    <label><input type="checkbox" checked={profile.hands!==false} onChange={e=>edit({...profile,hands:e.target.checked})}/> Hand reach</label>
    {motion&&profile.hands!==false&&<>
      <small>Pin wrist at current frame. Edit position in metres and frame range for this clip.</small>
      {["left","right"].map(side=>{
        const key=motion.id+":"+side,pin=profile.pins?.[key],last=motion.frame_count-1;
        const patch=(changes:Partial<NonNullable<typeof pin>>)=>edit({...profile,pins:{...profile.pins,[key]:{...pin!,...changes}}});
        return <div key={side} className="pin-row">
          <button className="secondary" onClick={()=>{
            if(pin){const pins={...profile.pins};delete pins[key];edit({...profile,pins});return}
            const point=capture(side);
            if(!point){notify("Map the arm, elbow and wrist first");return}
            patch({point,start:frame,end:last,weight:1});
          }}>{pin?"Release":"Pin"} {side} hand</button>
          {pin&&<>
            <div>{["X","Y","Z"].map((axis,i)=><label key={axis}>{axis}<input type="number" step=".01" value={+pin.point[i].toFixed(4)} onChange={e=>patch({point:pin.point.map((v,j)=>j===i?+e.target.value:v)})}/></label>)}</div>
            <div><label>From<input type="number" min={0} max={pin.end} value={pin.start} onChange={e=>patch({start:Math.max(0,Math.min(pin.end,Math.round(+e.target.value)))})}/></label>
            <label>To<input type="number" min={pin.start} max={last} value={pin.end} onChange={e=>patch({end:Math.min(last,Math.max(pin.start,Math.round(+e.target.value)))})}/></label></div>
            <label>Strength<input type="range" min="0" max="1" step=".05" value={pin.weight} onChange={e=>patch({weight:+e.target.value})}/></label>
          </>}
        </div>
      })}
    </>}
   </details>
   <div className="rig-actions"><button className="secondary" onClick={()=>edit(defaults)}>Auto detect</button>
    <button className="secondary" onClick={()=>{update(profileFor(id));notify("Saved settings restored")}}>Revert</button></div>
   <button className="primary" onClick={()=>{try{localStorage.setItem(keyFor(id),JSON.stringify(profile));notify("Saved for this character in this browser")}catch{notify("Browser storage unavailable")}}}>Save profile</button>
   <small role="status">{notice||"Changes apply to preview and export."}</small>
   <label><Search/><input placeholder="Find joint or bone" value={query} onChange={e=>filter(e.target.value)}/></label>
   <label><input type="checkbox" checked={missing} onChange={e=>onlyMissing(e.target.checked)}/> Unmapped only</label>
   {matches.map(k=><div key={k} className="rig-slot">
     <label htmlFor={"rig-"+k}>{label(k)}<small>{k in profile.manual?"Manual":mapping[k]?"Auto":"Unassigned"}</small></label>
     <select id={"rig-"+k} aria-label={label(k)} value={mapping[k]||""} onChange={e=>{
       const v=e.target.value, manual={...profile.manual};
       for(const old of joints)if(v&&mapping[old]===v)manual[old]="";
       manual[k]=v;edit({...profile,manual});
     }}>
       <option value="">Unassigned</option>
       {list.map(n=><option key={n} value={n}>{n}{n!==mapping[k]&&Object.values(mapping).includes(n)?" · reassign":""}</option>)}
     </select>
   </div>)}
   {!matches.length&&<small>No matching joints</small>}
 </div>
}
