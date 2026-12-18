"""Gen 4 inference. Only the single checkpoint is opened at runtime."""
import re
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.special import expit
from .core import _tokens, _split_actions, _best_dataset


class Gen4:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f["schema"])!="motionforge.gen4.1":
                raise ValueError("Invalid Gen 4 model")
            self.catalog=[dict(label=str(s),id=i) for i,s in enumerate(f["labels"])]
            self.codes=f["codes"]
            self.params={k:f[k].astype(np.float32) for k in
                         ("space","time","mean","scale","unit","w1","w2","b1","b2","travel","seconds")}
        self.groups={}
        for item in self.catalog:
            self.groups.setdefault(item["label"].casefold(),[]).append(item["id"])

    def decode(self,i):
        p=self.params
        y=p["time"] @ (self.codes[i]*p["unit"][i]*p["scale"])
        h=y@p["w1"].T+p["b1"]
        raw=y@p["space"].T+p["mean"]+(h*expit(h))@p["w2"].T+p["b2"]
        return raw[:,:-3].reshape(64,-1,3),raw[:,-3:]/4

    def match(self,part,seed):
        words=_tokens(part)-{"person","please","someone","forward"}
        alias={"walk":"normal walk","wave":"waving","jump":"jump up","run":"run forward","idle":"standing idle"}
        label=alias.get(next(iter(words)),"") if len(words)==1 else ""
        if label not in self.groups:
            item,score=_best_dataset(part,self.catalog)
            if item is None or score<.25:
                raise ValueError("Unknown Gen 4 action: "+part)
            label=item["label"].casefold()
        options=self.groups[label]
        return options[int(seed or 0)%len(options)]

    def generate(self,prompt,duration=4,fps=30,seed=0,loop=False):
        parts=_split_actions(prompt)
        if not 1<=len(parts)<=8 or not 0<duration<=60 or not 1<=fps<=120:
            raise ValueError("Use 1-8 actions and up to 60 seconds")
        actions=[]
        for part in parts:
            m=re.search(r"(?:for\s+)?(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s\b|ثانیه)",part)
            seconds=float(m[1]) if m else None
            if m:
                if not 0<seconds<=60: raise ValueError("Invalid duration")
                part=part.replace(m[0],"").strip()
            i=self.match(part,seed)
            actions.append((i,seconds))
        spare=duration-sum(s or 0 for _,s in actions)
        missing=sum(s is None for _,s in actions)
        if missing and spare<=0: raise ValueError("No time left for untimed actions")
        poses=[]; roots=[]; starts=[]; labels=[]; gait=False
        for i,seconds in actions:
            count=max(1,round((seconds or spare/missing)*fps))
            start=sum(map(len,poses))
            if start+count>60*fps: raise ValueError("Sequence exceeds 60 seconds")
            label=self.catalog[i]["label"]
            labels.append(label)
            starts.append(start)
            pose,root=self.decode(i)
            native=max(1,float(self.params["seconds"][i])*fps)
            stride=bool(_tokens(label)&{"walk","run","jog"})
            gait |= stride
            cyclic=(stride or bool(_tokens(label)&{"wave","clap","idle"})) and native<=2.5*fps
            phase=np.arange(count)/native
            if loop and cyclic and count>1:
                phase=np.linspace(0,max(1,round(phase[-1])),count)
            if cyclic:
                pose[-1]=pose[0]
                root[-1]=root[0]
                phase_local=phase%1
            else:
                phase=np.minimum(phase,1)
                phase_local=phase
            u=phase_local*63
            lo=u.astype(int)
            hi=np.minimum(lo+1,63)
            def interpolate(x):
                w=(u-lo).reshape((-1,)+(1,)*(x.ndim-1))
                return x[lo]+(x[hi]-x[lo])*w
            body=interpolate(pose)
            xyz=interpolate(root)
            xyz=xyz-xyz[0]+phase[:,None]*self.params["travel"][i]
            body=gaussian_filter1d(body,max(.45,fps*.025),axis=0,mode="nearest")
            if poses:
                k=min(count,max(2,round(.28*fps)))
                prev=Rotation.from_euler("XYZ",np.tile(poses[-1][-1],(k,1)))
                diff=prev.inv()*Rotation.from_euler("XYZ",body[:k].reshape(-1,3))
                t=np.linspace(0,1,k)[:,None,None]
                v=diff.as_rotvec().reshape(k,-1,3)*t*t*(3-2*t)
                body[:k]=(prev*Rotation.from_rotvec(v.reshape(-1,3))).as_euler("XYZ").reshape(k,-1,3)
                xyz+=roots[-1][-1]
            poses.append(body);roots.append(xyz)
        body=np.concatenate(poses)
        if loop: body[-1]=body[0]
        return ((body+np.pi)%(2*np.pi)-np.pi).astype("f"),np.concatenate(roots).astype("f"),dict(
            actions=labels,starts=starts,gait=gait)


@lru_cache(maxsize=1)
def load(path,stamp):
    return Gen4(path)
