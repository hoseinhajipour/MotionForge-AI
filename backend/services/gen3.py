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
