import {Euler} from "three"

// Generated face pivots sit behind the surface. Positive X opens the jaw.
export function facePose(name:string,rest:Euler,values:Map<string,number>){
 const out=rest.clone()
 const side=name.endsWith("Left")?"left":"right"
 const get=(k:string)=>Math.max(0,Math.min(1,values.get(k)??0))
 if(/jaw|mandible/i.test(name))out.x+=get("jawopen")*(name==="mixamorigFaceJaw"?.22:.35)
 if(name.startsWith("mixamorigFace")){
   if(name.includes("Brow"))out.x+=.14*get("browdown"+side)-.17*get("browouterup"+side)-.1*get("browinnerup")
   if(name.includes("Eyelid"))out.x+=.24*get("eyeblink"+side)-.08*get("eyewide"+side)
   if(name.includes("Mouth")){
     out.x+=.12*get("mouthfrown"+side)-.16*get("mouthsmile"+side)
     out.y+=(side==="left"?1:-1)*(.1*get("mouthsmile"+side)-.12*get("mouthpucker"))
   }
 }
 return out
}
