"""Bake a hinged door and a grasped bottle on a Y-up Mixamo skeleton."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from backend.services.character_analysis import _read_glb_json
from motionforge.skeleton import CANONICAL_JOINTS as J


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def aim(a, b):
    a, b = unit(a), unit(b)
    return R.from_quat(np.r_[np.cross(a,b), max(1e-9, 1+a@b)]).as_matrix()


def bake(motion, path, starts):
    nodes = (_read_glb_json(path) or {}).get("nodes", [])
    lookup = {n.get("name","").split(":")[-1].lower():i for i,n in enumerate(nodes)}
    mapping = dict(hips="hips", spine="spine", spine1="chest", spine2="upper_chest",
                   neck="neck", head="head")
    for side in ("left","right"):
        for suffix, joint in zip(("shoulder","arm","forearm","hand"),
                                 ("clavicle","upper_arm","forearm","hand")):
            mapping[side+suffix] = side+"_"+joint
    if not mapping.keys() <= lookup.keys():
        return None
    parents = {child:i for i,n in enumerate(nodes) for child in n.get("children",[])}
    indices = {lookup[k]:J.index(v) for k,v in mapping.items()}
    bind = []
    for node in nodes:
        if "matrix" in node:
            bind.append(np.array(node["matrix"]).reshape(4,4).T.copy())
            continue
        t = np.eye(4)
        t[:3,:3] = R.from_quat(node.get("rotation",[0,0,0,1])).as_matrix()*node.get("scale",[1]*3)
        t[:3,3] = node.get("translation",[0]*3)
        bind.append(t)
    body = motion["body_rotations"]
    _, opening, take, close, sip = starts
    props = []
    relaxed = body[0].copy()
    for f, row in enumerate(body):
        def world(i):
            t = bind[i].copy()
            if i in indices:
                t[:3,:3] = t[:3,:3] @ R.from_euler("XYZ",row[indices[i],:3]).as_matrix()
            return world(parents[i]) @ t if i in parents else t
        def pos(name):
            return world(lookup[name])[:3,3] + motion["root_translation"][f]
        def ease(a,b):
            x = np.clip((f-a)/max(b-a,1),0,1)
            return x*x*(3-2*x)
        if f == 0:
            scale = float(pos("hips")[1])
            if not .65 < scale < 1.5:
                return None
        angle = 1.32*(ease(opening+.32*(take-opening),take)-ease(close,sip-5))
        handle = scale*(np.array([.54,1.26,.43]) +
                        R.from_euler("y",-angle).apply([-.43,0,-.04]))
        pickup = take+.38*(close-take)
        length = len(body)-1-sip
        raise_arm = ease(sip,sip+.38*length)
        lower = ease(sip+.73*length,len(body)-1)
        tilt = 1.65*(ease(sip+.22*length,sip+.53*length)-ease(sip+.66*length,sip+.92*length))
        axis = np.array([0,np.cos(tilt),-np.sin(tilt)])
        shelf = scale*np.array([.015,1.22,.49])
        carry = scale*np.array([-.22,1.15,.22])
        mouth = pos("head")+unit(world(lookup["head"])[:3,:3]@np.array([0,.045,.125]))*.133*scale
        bottle = shelf + (carry-shelf)*ease(pickup,close)
        bottle[1] += .045*scale*np.sin(np.pi*ease(pickup,close))
        bottle += (mouth-.14*scale*axis-bottle)*raise_arm*(1-lower)
        props.append([float(angle),*bottle.tolist(),float(tilt)])
        for side, sign, target, weight in (
            ("left",1,handle,ease(opening-4,opening+.32*(take-opening))*(1-ease(sip-5,sip+10))),
            ("right",-1,bottle,ease(take-5,pickup))):
            # The captured drink uses the opposite hand. Release back to idle.
            for joint in ("upper_arm","forearm","hand"):
                idx = J.index(side+"_"+joint)
                row[idx] = relaxed[idx]
            if weight <= 0:
                continue
            arm, fore, hand = [side+x for x in ("arm","forearm","hand")]
            shoulder, elbow, wrist = map(pos,(arm,fore,hand))
            a,b = np.linalg.norm(elbow-shoulder),np.linalg.norm(wrist-elbow)
            grip = scale*np.array([-.045*sign,.025+.055*tilt/1.65 if sign < 0 else .025,.077])
            delta = target-grip-shoulder
            direction = unit(delta)
            distance = np.clip(np.linalg.norm(delta),abs(a-b)+.001,a+b-.001)
            pole = np.array([sign*.65,-1,-.38])
            bend = unit(pole-direction*(pole@direction))
            along = (a*a-b*b+distance*distance)/(2*distance)
            mid = shoulder+direction*along+bend*np.sqrt(max(0,a*a-along*along))
            end = shoulder+distance*direction
            saved = []
            for name, child, vector in ((arm,fore,mid-shoulder),(fore,hand,end-mid),
                                        (hand,side+"handmiddle1",grip)):
                if child not in lookup:
                    continue
                i = lookup[name]
                joint = indices[i]
                original = R.from_euler("XYZ",row[joint,:3])
                saved.append((joint,original))
                row[joint,:3] = 0
                basis = world(i)[:3,:3]
                local = np.linalg.solve(basis,vector)
                source = np.linalg.solve(basis,pos(child)-pos(name))
                row[joint,:3] = R.from_matrix(aim(source,local)).as_euler("XYZ")
            for joint, original in saved:
                diff = original.inv()*R.from_euler("XYZ",row[joint,:3])
                row[joint,:3] = (original*R.from_rotvec(weight*diff.as_rotvec())).as_euler("XYZ")
            for finger in ("index","middle","ring","pinky"):
                for part in (1,2,3):
                    idx = J.index(f"{side}_{finger}_{part}")
                    row[idx,:3] = relaxed[idx,:3]
                    row[idx,0] += weight * (.35 if part==1 else .8)
    motion["body_mask"] = np.any(body != 0,axis=2).astype(np.uint8)
    return dict(scale=scale, frames=props)
