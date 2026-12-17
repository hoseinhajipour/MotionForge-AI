"""Adapt a seated TV hold to the loaded skeleton and align the seat cushion."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from backend.services.character_analysis import _read_glb_json
from motionforge.skeleton import CANONICAL_JOINTS as J
from rigging.constraints import BOUNDS


def bake(motion,path,plan):
    nodes = (_read_glb_json(path) or {}).get("nodes",[])
    ids = {n.get("name","").split(":")[-1].lower():i for i,n in enumerate(nodes)}
    parents = {child:i for i,n in enumerate(nodes) for child in n.get("children",[])}
    mapping = dict(hips="hips",spine="spine",spine1="chest",spine2="upper_chest")
    for side in ("left","right"):
        for suffix,j in zip(("shoulder","arm","forearm","hand","upleg","leg"),
                            ("clavicle","upper_arm","forearm","hand","upper_leg","lower_leg")):
            mapping[side+suffix] = side+"_"+j
    if not mapping.keys() <= ids.keys():
        return None
    indices = {ids[k]:J.index(v) for k,v in mapping.items()}
    body = motion["body_rotations"]
    start,end = (0,len(body)) if plan.get("seated_tv") else plan["starts"][2:4]
    mid = (start+end)//2
    pose = body[mid,:,:3].astype(float)
    bind = []
    for n in nodes:
        t = np.eye(4)
        t[:3,:3] = Rotation.from_quat(n.get("rotation",[0,0,0,1])).as_matrix()*n.get("scale",[1]*3)
        t[:3,3] = n.get("translation",[0]*3)
        bind.append(np.asarray(n["matrix"]).reshape(4,4).T.copy() if "matrix" in n else t)
    def world(i):
        t = bind[i].copy()
        if i in indices:
            t[:3,:3] = t[:3,:3]@Rotation.from_euler("XYZ",pose[indices[i]]).as_matrix()
        return world(parents[i])@t if i in parents else t
    def pos(name):
        return world(ids[name])[:3,3]
    scale = float(pos("hips")[1])
    if not .65 < scale < 1.5:
        return None
    center = pos("hips")+motion["root_translation"][mid]
    center[1] -= .105*scale
    center[2] += .075*scale
    phase = np.arange(len(body))
    fade = min(round(float(motion["fps"])*.4),max(1,(end-start)//3))
    weight = np.clip(np.minimum(phase-start,end-1-phase)/fade,0,1)
    if start==0:
        weight[:] = 1
    weight = weight**2*(3-2*weight)
    for side in ("left","right"):
        names = [side+"_upper_arm",side+"_forearm"]
        joints = [J.index(j) for j in names]
        source = pose[joints].ravel().copy()
        goal = .36*pos(side+"upleg")+.64*pos(side+"leg")+[0,.115*scale,0]
        def error(x):
            pose[joints] = x.reshape(2,3)
            return np.r_[pos(side+"hand")-goal,.016*(x-source)]
        lo,hi = np.radians([BOUNDS[j] for j in names]).reshape(-1,2).T
        solution = least_squares(error,np.clip(source,lo,hi),bounds=(lo,hi),max_nfev=35)
        body[:,joints,:3] += weight[:,None,None]*(solution.x-source).reshape(2,3)
    return dict(center=center.tolist(),scale=scale)
