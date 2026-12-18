"""Text-conditioned temporal motion restoration on variable length 6D guides."""
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from motionforge.core import _text_features, dataset_signature
from motionforge.gen2 import MAIN

WIDTH = 6*len(MAIN)
SCHEMA = "motionforge.temporal.3"


def features(body, root, fps):
    matrices = Rotation.from_euler("XYZ",body[:,MAIN,:3].reshape(-1,3)).as_matrix()
    six = matrices[:,:2].reshape(len(body),-1)
    velocity = np.diff(root,axis=0,prepend=root[:1])*fps
    return np.column_stack((six,velocity/4)).astype(np.float32)


def rotations(six):
    x,y = six.reshape(-1,2,3).transpose(1,0,2)
    x = x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
    z = np.cross(x,y)
    z /= np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
    return Rotation.from_matrix(np.stack((x,np.cross(z,x),z),axis=1))


def network():
    from torch import nn
    class Residual(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv1d(64,64,5,groups=64,dilation=dilation,padding=2*dilation,padding_mode="replicate"),
                nn.SiLU(), nn.Conv1d(64,64,1))

        def forward(self, x):
            return x + self.block(x)

    return nn.Sequential(nn.Conv1d(WIDTH+99,64,1), nn.SiLU(),
                         *(Residual(d) for d in (1,2,4,2,1)),
                         nn.Conv1d(64,WIDTH+5,1))


def contact_targets(body,root,fps):
    # Approximate ankle heights on a normalized Y-up skeleton for supervision.
    from motionforge.skeleton import CANONICAL_JOINTS as joints
    def matrix(name):
        return Rotation.from_euler("XYZ",body[:,joints.index(name),:3]).as_matrix()
    heights = []
    for side in ("left","right"):
        thigh = matrix("hips") @ matrix(side+"_upper_leg")
        shin = thigh @ matrix(side+"_lower_leg")
        heights.append(root[:,1]-.43*thigh[:,1,1]-.42*shin[:,1,1])
    h = np.column_stack(heights)
    return ((h-h.min()<.055)&(abs(np.diff(h,axis=0,prepend=h[:1]))*fps<.65)).astype(np.float32)


@lru_cache(maxsize=1)
def load(path,stamp,signature):
    import torch
    with np.load(path,allow_pickle=False) as data:
        if str(data["schema"])!=SCHEMA or str(data["signature"])!=signature:
            raise ValueError("Update Gen 3 for the current dataset.")
        model = network()
        model.load_state_dict({k:torch.from_numpy(data[k]) for k in model.state_dict()})
        if "pose_scale" in data:
            head = upper_head()
            head.load_state_dict({k:torch.from_numpy(data["pose."+k]) for k in head.state_dict()})
            # Keep the auxiliary head out of Sequential.forward.
            object.__setattr__(model,"pose_head",head.eval().to("cuda" if torch.cuda.is_available() else "cpu"))
            model.pose_scale = data["pose_scale"]
    return model.eval().to("cuda" if torch.cuda.is_available() else "cpu")


def quality(body,root,fps):
    matrices = Rotation.from_euler("XYZ",body[:,MAIN,:3].reshape(-1,3))
    if len(body)<3:
        return dict(joint_accel=0.,hip_peak=0.,root_accel=0.)
    velocity = (matrices[:-len(MAIN)].inv()*matrices[len(MAIN):]).as_rotvec().reshape(len(body)-1,-1,3)*fps
    return dict(joint_accel=float(np.linalg.norm(np.diff(velocity,axis=0),axis=-1).mean()*fps),
                hip_peak=float(np.linalg.norm(velocity[:,MAIN.index(1)],axis=1).max()),
                root_accel=float(np.linalg.norm(np.diff(root,n=2,axis=0),axis=1).mean()*fps**2))


def refine(path,datasets,prompt,body,root,fps):
    import torch
    model = load(path,path.stat().st_mtime_ns,dataset_signature(datasets))
    base = features(body,root,fps)
    caption = np.broadcast_to(_text_features(prompt),(len(body),96))
    x = torch.from_numpy(np.column_stack((base,caption)).astype(np.float32))
    with torch.inference_mode():
        out = model(x.T[None].to(next(model.parameters()).device))[0].T.cpu().numpy()
    # Bound neural corrections to protect clean captures from large deviations.
    refined = base + np.clip(out[:,:WIDTH+3],-.055,.055)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite Gen 3 prediction")
    candidate = body.copy()
    candidate[:,MAIN,:3] = rotations(refined[:,:WIDTH]).as_euler("XYZ").reshape(len(body),-1,3)
    correction = np.cumsum((refined[:,-3:]-base[:,-3:])*4/fps,axis=0)
    correction -= correction[0].copy()
    correction -= np.linspace(0,1,len(body))[:,None]*correction[-1]
    before = quality(body,root,fps)
    after = quality(candidate,root,fps)
    if after["joint_accel"] <= before["joint_accel"]*1.03+.02 and after["hip_peak"] <= before["hip_peak"]*1.1+.01:
        body[:] = candidate
    adjusted = root+np.clip(correction,-.025,.025)
    if quality(body,adjusted,fps)["root_accel"] <= before["root_accel"]*1.02+.005:
        root[:] = adjusted
    return 1/(1+np.exp(-np.clip(out[:,-2:],-30,30)))

# The upper-body head reads the frozen temporal encoder plus height and action.
UPPER = [2,3,4,5,7,9,10,27,29,30]
FAMILIES = {
    "walk": ("normal walk","walking","walk","walking forward","female walk","male walk","standard walk"),
    "wave": ("waving","wave","hand waving","waving gesture"),
    "jump": ("jump","jump up","standing jump","jumping in place","jumping and landing in place"),
}


def upper_head():
    from torch import nn
    return nn.Sequential(nn.Linear(87,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),
                         nn.Linear(32,3*len(UPPER)))


def upper_inputs(model,body,root,fps,family,rig):
    from .gen3_pose import descriptors
    import torch
    base = features(body,root,fps)
    caption = np.broadcast_to(_text_features(family),(len(body),96))
    device = next(model.parameters()).device
    x = torch.as_tensor(np.column_stack((base,caption)),dtype=torch.float32,device=device)
    with torch.no_grad():
        x = model[:-1](x.T[None])
        extra = np.zeros((len(body),4),np.float32)
        extra[:,0] = root[:,1]*5
        extra[:,1+list(FAMILIES).index(family)] = 2
        extra = np.column_stack((extra,descriptors(rig,body[:,:,:3])*3))
        return torch.cat((x[0].T*.14,torch.as_tensor(extra,dtype=torch.float32,device=device)),dim=1)


def learned_pose(model,motion,plan,fps,path):
    from .gen3_pose import read_rig
    import torch
    from scipy.ndimage import gaussian_filter1d
    if not hasattr(model,"pose_head") or plan.get("interaction") or plan.get("seated_tv"):
        return
    rig = read_rig(path)
    if rig is None: return
    body = motion["body_rotations"]
    starts = list(plan.get("starts") or [0])
    for label,a,b in zip(plan.get("actions",[]),starts,starts[1:]+[len(body)]):
        family = next((k for k,v in FAMILIES.items() if label.lower().strip() in v),None)
        if not family or b-a<5:
            continue
        with torch.inference_mode():
            x = upper_inputs(model,body[a:b],motion["root_translation"][a:b],fps,family,rig)
            delta = model.pose_head(x).cpu().numpy()*model.pose_scale
        if family=="jump":
            delta.reshape(-1,len(UPPER),3)[:,[5,6,8,9]] = 0
        if family=="wave":
            # Hand heights in the two nine-component rig descriptors.
            active = [5,6] if x[:,70].mean()>x[:,79].mean() else [8,9]
            delta.reshape(-1,len(UPPER),3)[:,active] = 0
        delta = gaussian_filter1d(delta,max(.5,.035*fps),axis=0,mode="nearest")
        if not np.isfinite(delta).all():
            raise ValueError("Invalid Gen 3 pose prediction")
        t = np.arange(b-a)
        if a: delta *= np.minimum(1,t/(fps*.23))[:,None]
        if b<len(body): delta *= np.minimum(1,t[::-1]/(fps*.23))[:,None]
        base = Rotation.from_euler("XYZ",body[a:b,UPPER,:3].reshape(-1,3))
        body[a:b,UPPER,:3] = (base*Rotation.from_rotvec(delta.reshape(-1,3))).as_euler("XYZ").reshape(b-a,-1,3)
