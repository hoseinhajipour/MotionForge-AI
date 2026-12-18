"""Rig-aware final stage for Gen 3. All offsets are baked into local XYZ channels."""
import re
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from backend.services.character_analysis import _read_glb_json
from motionforge.skeleton import CANONICAL_JOINTS as J


def articulate(motion, path, plan, fps):
    actions = plan.get("actions", [])
    if not actions or plan.get("interaction") or plan.get("seated_tv"):
        return
    rig = read_rig(path)
    if rig is None:
        return
    ids, parents, joints, bind = rig
    body = motion["body_rotations"]
    starts = list(plan.get("starts") or [0])
    for action,start,end in zip(actions,starts,starts[1:]+[len(body)]):
        label = action.lower().strip()
        walk = label in ("normal walk","walking","walk","walking forward","female walk","male walk")
        wave = label in ("waving","wave","hand waving")
        jump = label in ("jump","jump up","standing jump")
        if not (walk or wave or jump) or end-start < 5:
            continue
        b = body[start:end,:,:3]
        original = b.copy()
        n = len(b)
        t = np.arange(n)
        def smooth(x):
            return gaussian_filter1d(x,max(.6,.055*fps),axis=0,mode="nearest")
        world, pos = transforms(rig,b)
        def lag(x,seconds):
            return np.interp(t-seconds*fps,t,x)
        def rotate(name,axis,degrees):
            b[:,J.index(name),axis] += np.radians(degrees)
        hips = pos("hips")
        scale = max(.1,np.median(hips[:,1]))
        stride = smooth((pos("leftfoot")-pos("rightfoot"))[:,2]/scale).clip(-.9,.9)
        active = "right" if np.mean(pos("righthand")[:,1]) > np.mean(pos("lefthand")[:,1]) else "left"
        if walk:
            twist = 7*stride
            lean = 3 + 1.1*np.abs(stride)
            roll = 1.8*lag(stride,.12)
        elif wave:
            sign = 1 if active=="right" else -1
            reach = smooth(pos(active+"hand")[:,0]-hips[:,0])/scale
            twist = 16*(reach-reach.mean())
            roll = .55*twist + sign*1.6*np.sin(t*2*np.pi/(fps*3.5))
            lean = 1.6*np.sin(t*2*np.pi/(fps*3.5))
        else:
            y = smooth(motion["root_translation"][start:end,1])/scale
            lean = np.clip(-34*y,-4,10)
            twist = 2*stride
            roll = .4*twist
        for name,weight,delay in (("spine",.32,0),("chest",.4,.035),("upper_chest",.28,.065),("neck",-.48,.09)):
            for axis,signal in enumerate((lean,twist,roll)):
                rotate(name,axis,weight*lag(signal,delay))
        for side,sign in (("left",1),("right",-1)):
            rotate(side+"_clavicle",1,sign*lag(roll,.06)*.65)
            if jump or (wave and side==active):
                continue
            swing = -.57*sign*lag(stride,.045) if walk else .012*lag(twist,.1)
            for part,child,x,z in (("arm","forearm",.17,swing-.13),
                                    ("forearm","hand",-.055,lag(swing,.055)+.21)):
                i = ids[side+part]
                transform = world(i)[:,:3,:3]
                direction = pos(side+child)-pos(side+part)
                target = np.column_stack((np.full(n,sign*x),-np.ones(n),z))
                inv = np.linalg.inv(transform)
                def local(v):
                    a = (inv @ v[:,:,None])[:,:,0]
                    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
                a,c = local(direction),local(target)
                delta = R.from_quat(np.column_stack((np.cross(a,c),np.maximum(1e-8,1+(a*c).sum(1)))))
                idx = joints[i]
                b[:,idx] = (R.from_euler("XYZ",b[:,idx])*delta).as_euler("XYZ")
        # Fade the correction at internal cuts without interpolating wrapped Euler angles.
        if len(actions)>1:
            w = np.ones(n)
            if start: w = np.minimum(w,t/(fps*.23))
            if end<len(body): w = np.minimum(w,t[::-1]/(fps*.23))
            for j in np.flatnonzero(np.any(original!=b,axis=(0,2))):
                base = R.from_euler("XYZ",original[:,j])
                diff = base.inv()*R.from_euler("XYZ",b[:,j])
                b[:,j] = (base*R.from_rotvec(diff.as_rotvec()*w[:,None])).as_euler("XYZ")


def read_rig(path):
    nodes = (_read_glb_json(path) or {}).get("nodes", [])
    ids = {re.sub(r"^mixamorig\d*[:_. -]*", "", n.get("name","").lower()):i for i,n in enumerate(nodes)}
    parents = {c:i for i,n in enumerate(nodes) for c in n.get("children",[])}
    names = dict(hips="hips", spine="spine", spine1="chest", spine2="upper_chest", neck="neck")
    for side in ("left","right"):
        for suffix,key in zip(("shoulder","arm","forearm","hand","upleg","leg","foot"),
                              ("clavicle","upper_arm","forearm","hand","upper_leg","lower_leg","foot")):
            names[side+suffix] = side+"_"+key
    if not names.keys() <= ids.keys():
        return
    joints = {ids[k]:J.index(v) for k,v in names.items()}
    bind = {}
    for i,n in enumerate(nodes):
        if "matrix" in n:
            bind[i] = np.array(n["matrix"]).reshape(4,4).T
        else:
            t = np.eye(4)
            t[:3,:3] = R.from_quat(n.get("rotation",[0,0,0,1])).as_matrix()*n.get("scale",[1]*3)
            t[:3,3] = n.get("translation",[0]*3)
            bind[i] = t
    return ids, parents, joints, bind


def transforms(rig,b):
    ids, parents, joints, bind = rig
    n = len(b)
    def world(i):
        local = np.broadcast_to(bind[i],(n,4,4)).copy()
        if i in joints:
            local[:,:3,:3] = local[:,:3,:3] @ R.from_euler("XYZ",b[:,joints[i]]).as_matrix()
        return world(parents[i]) @ local if i in parents else local
    def pos(name):
        return world(ids[name])[:,:3,3]
    return world,pos


def descriptors(rig,b):
    """Gravity in bone coordinates and relative foot/hand position."""
    world,pos = transforms(rig,b)
    hips = pos("hips")
    scale = max(.1,np.median(hips[:,1]))
    features = [(pos("leftfoot")-pos("rightfoot"))[:,2]/scale]
    for side in ("left","right"):
        features.append((pos(side+"hand")-hips)/scale)
        for part in ("arm","forearm"):
            basis = world(rig[0][side+part])[:,:3,:3]
            features.append(basis[:,1,:]/np.maximum(1e-7,np.linalg.norm(basis[:,1,:],axis=1,keepdims=True)))
    return np.column_stack(features)
