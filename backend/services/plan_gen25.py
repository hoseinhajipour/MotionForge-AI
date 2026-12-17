"""Plan multi-action guides and sample them in physical time."""
import re
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from motionforge.core import _best_dataset, _split_actions, _tokens, _sequence, _resample
from backend.services.local_motion_model import _read_clip, _run_cycle


def blend(a,b,t):
    shape = b.shape
    x = Rotation.from_euler("XYZ",np.broadcast_to(a,shape).reshape(-1,3))
    y = Rotation.from_euler("XYZ",b.reshape(-1,3))
    v = (x.inv()*y).as_rotvec().reshape(shape)
    return (x*Rotation.from_rotvec((v*t[:,None,None]).reshape(-1,3))).as_euler("XYZ").reshape(shape)


def sample(body,root,n):
    phase = np.linspace(0,len(body)-1,n)
    i = phase.astype(int)
    return blend(body[i],body[np.minimum(i+1,len(body)-1)],phase-i),_resample(root,n)


def choose(part,data,previous):
    words = _tokens(part)-{"person","someone","please","first","then","forward"}
    if "climbs" in words:
        words = (words-{"climbs"}) | {"climb"}
    label = {frozenset(["run"]):"run forward",frozenset(["walk"]):"normal walk",
             frozenset(["wave"]):"waving",frozenset(["jump"]):"jump up",
             frozenset(["idle"]):"standing idle"}.get(frozenset(words))
    if words-{"up","upward","upwards"} == {"climb","ladder"}:
        label = "climbing up a ladder"
    clip,score = _best_dataset(part,data)
    if score < .25 and words and "person" in _tokens(part):
        candidate, confidence = _best_dataset(re.sub(r"\bperson\b","",part,flags=re.I),data)
        if candidate and words <= _tokens(candidate["label"]):
            clip,score = candidate,confidence
    preferred = [d for d in data if d["label"].lower()==label]
    if not preferred and (clip is None or score<.25):
        raise ValueError(f"No reliable Gen 2.5 reference for {part}")
    candidates = preferred or [d for d in data if d["label"]==clip["label"]]
    def cost(item):
        pose,_ = _read_clip(item["motion_path"])
        if previous is None:
            return np.mean(np.abs(np.diff(pose,n=2,axis=0))) if len(pose)>2 else 100
        delta = Rotation.from_euler("XYZ",previous).inv()*Rotation.from_euler("XYZ",pose[0])
        return delta.magnitude().mean()
    return min(candidates,key=cost), bool(words & {"walk","run","jog"})


def climb_cycle(body,root,count,rate,fps):
    # Keep the rise across strides. Interpolate on SO(3) across Euler seams.
    period = len(body)-1
    phase = np.arange(count)*rate/fps
    index = np.arange(len(body))
    local = phase % period
    i = local.astype(int)
    poses = body.copy()
    poses[-1] = poses[0]
    pose = blend(poses[i],poses[i+1],local-i)
    displacement = root[-1]-root[0]
    offset = root-root[0]-index[:,None]/period*displacement
    xyz = offset[i]+(offset[i+1]-offset[i])*(local-i)[:,None]
    xyz[:,1] += phase/period*displacement[1]
    return pose,xyz


def plan(prompt,data,duration,fps,speed,loop):
    text = " ".join(prompt.lower().split())
    if ("refrigerator" in _tokens(text) or
        (re.search(r"\b(?:tv|television|drink|drinking)\b",text) and "sit" in _tokens(text))):
        special = _sequence(prompt,data,duration,fps,speed,
                            lambda path,n:sample(*_read_clip(path),n))
        if special is not None:
            return special
    text = re.sub(r"\b(?:after which|afterward|next)\b","then",text)
    parts = _split_actions(text.replace("،",","))
    if not 1<=len(parts)<=8:
        raise ValueError("Use one to eight actions.")
    actions = []
    previous = None
    for part in parts:
        match = re.search(r"(?:for\s+)?(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s\b|ثانیه)",part)
        seconds = float(match[1]) if match else None
        if match:
            part = (part[:match.start()]+part[match.end():]).strip() or "idle"
            if not 0<seconds<=60:
                raise ValueError("Action duration must be in (0,60].")
        if re.search(r"\b(?:wait|pause|remain standing|stand still)\b",part):
            part = "idle"
        clip,gait = choose(part,data,previous)
        body,root = _read_clip(clip["motion_path"])
        previous = body[-1]
        native = max(2,round((len(body)-1)*fps/(clip.get("source_fps") or 30)))
        count = max(1,round(seconds*fps)) if seconds else native
        repeat = gait or bool(_tokens(part)&{"wave","clap"}) or clip["label"].lower()=="climbing up a ladder"
        actions.append([clip,gait,body,root,native,count,seconds,repeat])
    budget = max(1,round(duration*fps))
    if len(parts)==1 and not actions[0][6]:
        actions[0][5] = budget
    elif len(parts)>1:
        flexible = [a for a in actions if not a[6] and a[7]]
        spare = budget-sum(a[5] for a in actions)
        if flexible and spare>0:
            for i,a in enumerate(flexible):
                a[5] += spare//len(flexible)+int(i<spare%len(flexible))
    if sum(a[5] for a in actions)>60*fps:
        raise ValueError("Sequence exceeds 60 seconds.")
    poses,offsets,starts = [],[],[]
    for clip,gait,body,root,native,count,_,repeat in actions:
        if clip["label"].lower()=="climbing up a ladder" and len(body)>1:
            cycle = climb_cycle(body,root,count,clip.get("source_fps") or 30,fps)
        else:
            cycle = _run_cycle(clip,count,fps,loop=loop) if repeat else None
        if cycle is None:
            pose,xyz = sample(body,root,min(count,native))
            indices = np.minimum(np.arange(count),len(pose)-1)
            pose,xyz = pose[indices],xyz[indices]
        else:
            pose,xyz = cycle
        starts.append(sum(map(len,poses)))
        xyz = xyz-xyz[0]
        if poses:
            k = min(len(pose),max(2,round(.32*fps)))
            t = np.linspace(0,1,k)
            pose[:k] = blend(poses[-1][-1],pose[:k],t*t*(3-2*t))
            xyz += offsets[-1][-1]
        poses.append(pose)
        offsets.append(xyz)
    body = np.concatenate(poses).astype(np.float32)
    root = np.concatenate(offsets).astype(np.float32)
    if len(actions)>1:
        root = gaussian_filter1d(root,.04*fps,axis=0,mode="nearest")
        root -= root[0].copy()
    return body,root,dict(actions=[a[0]["label"] for a in actions],starts=starts,
                          clips=[a[0]["id"] for a in actions],gait=any(a[1] for a in actions),
                          playback_speed=1. if any(a[6] for a in actions) else speed)
