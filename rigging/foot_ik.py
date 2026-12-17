"""Bounded CCD leg correction against world-space stance anchors."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from motionforge.skeleton import CANONICAL_JOINTS as J


def forward(chains,body,root):
    rig,mapped = chains
    world = {None:(np.eye(3),root)}
    for i,parent,joint,basis,offset in rig:
        parent_basis,origin = world[parent]
        position = origin+parent_basis@offset
        axes = parent_basis@basis
        if joint is not None:
            axes = axes@Rotation.from_euler("XYZ",body[:,joint,:3]).as_matrix()
        world[i] = axes,position
    return {name:world[i] for name,i in mapped.items()}


def correct(chains,motion,clearance,fps,limits,travelling):
    body,root = motion["body_rotations"],motion["root_translation"]
    probability = motion["contact_probability"]
    metrics = {}
    for side_index,side in enumerate(("left","right")):
        foot = side+"_foot"
        original = forward(chains,body,root)[foot][1]
        height = clearance[:,2*side_index:2*side_index+2].min(1)
        stance = (height<.018+.025*probability[:,side_index]) & (np.abs(np.gradient(height))*fps<.7)
        target = original.copy()
        for start,end in np.flatnonzero(np.diff(np.r_[False,stance,False])).reshape(-1,2):
            if end-start < 2:
                continue
            if travelling:
                target[start:end,::2] = np.median(original[start:end,::2],axis=0)
            target[start:end,1] -= height[start:end]
        displacement = target-original
        displacement *= np.minimum(1,.065/np.maximum(np.linalg.norm(displacement,axis=1,keepdims=True),1e-8))
        target = original+gaussian_filter1d(displacement,max(.5,.028*fps),axis=0)
        if not np.any(displacement):
            continue
        joints = [side+"_lower_leg",side+"_upper_leg"]
        ids = [J.index(j) for j in joints]
        saved = body[:,ids,:3].copy()
        for _ in range(3):
            for name,j in zip(joints,ids):
                world = forward(chains,body,root)
                axes,pivot = world[name]
                def local(point):
                    x = np.linalg.solve(axes,(point-pivot)[...,None])[...,0]
                    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
                delta = np.cross(local(world[foot][1]),local(target))
                current = Rotation.from_euler("XYZ",body[:,j,:3])
                angles = (current*Rotation.from_rotvec(np.clip(delta,-.07,.07))).as_euler("XYZ")
                body[:,j,:3] = np.clip(angles,limits[j,:,0],limits[j,:,1])
        fixed = forward(chains,body,root)[foot][1]
        mask = stance[1:] & stance[:-1]
        def slip(p):
            return float(np.linalg.norm(np.diff(p[:,::2],axis=0)[mask],axis=1).mean()*fps) if mask.any() else 0.
        rejected = (np.linalg.norm(fixed-target)>np.linalg.norm(original-target)
                    or (travelling and slip(fixed)>slip(original)+1e-6))
        if rejected:
            body[:,ids,:3] = saved
            fixed = original
        metrics[side] = dict(stance_frames=int(stance.sum()),before_mps=slip(original),
                             after_mps=slip(fixed),accepted=bool(not rejected))
    return metrics
