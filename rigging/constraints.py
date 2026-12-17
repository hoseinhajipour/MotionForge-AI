"""Lightweight contact constraints for Y-up Mixamo rigs. Angles are local XYZ radians."""
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from backend.services.character_analysis import _read_glb_json
from rigging.canonical_skeleton import CANONICAL_JOINTS

# Conservative editing envelopes in degrees, relative to the bind pose.
LIMITS = {
    "lower_leg": [(-155, 5), (-25, 25), (-20, 20)],
    "upper_leg": [(-55, 140), (-70, 70), (-80, 80)],
    "foot": [(-65, 65), (-45, 45), (-45, 45)],
    "toe": [(-55, 80), (-25, 25), (-25, 25)],
    "head": [(-55, 55), (-80, 80), (-45, 45)],
    "neck": [(-40, 40), (-55, 55), (-35, 35)],
    "spine": [(-45, 55), (-45, 45), (-40, 40)],
    "chest": [(-40, 45), (-50, 50), (-40, 40)],
    "upper_chest": [(-40, 45), (-50, 50), (-40, 40)],
    "forearm": [(-45, 45), (-100, 100), (-155, 155)],
    "hand": [(-90, 90), (-90, 90), (-90, 90)],
}
BOUNDS = {name: LIMITS.get(re.sub("^(left|right)_", "", name), [(-180, 180)] * 3)
          for name in CANONICAL_JOINTS}
LEGS = {"hips": "hips"}
for side in ("left", "right"):
    for source, target in zip(("upleg", "leg", "foot", "toebase"),
                              ("upper_leg", "lower_leg", "foot", "toe")):
        LEGS[side + source] = f"{side}_{target}"


@lru_cache(maxsize=12)
def _chains(path, stamp):
    gltf = _read_glb_json(path) or {}
    nodes = gltf.get("nodes", [])
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    joints = {i for skin in gltf.get("skins", []) for i in skin.get("joints", [])}
    mapped = {}
    for i in joints:
        name = re.sub(r"^mixamorig\d*[:_. -]*", "", nodes[i].get("name", "").lower())
        if name in LEGS:
            mapped[LEGS[name]] = i
    if len(mapped) != len(LEGS):
        return None
    order = []
    for side in ("left", "right"):
        i = mapped[side + "_toe"]
        chain = []
        while i is not None:
            if i in chain:
                return None
            chain.append(i)
            i = parents.get(i)
        if not all(mapped[k] in chain for k in mapped if k == "hips" or k.startswith(side)):
            return None
        order.extend(i for i in reversed(chain) if i not in order)
    indices = {i: CANONICAL_JOINTS.index(k) for k, i in mapped.items()}
    rig = []
    for i in order:
        node = nodes[i]
        if "matrix" in node:
            matrix = np.asarray(node["matrix"]).reshape(4, 4).T
            basis, offset = matrix[:3, :3], matrix[:3, 3]
        else:
            basis = Rotation.from_quat(node.get("rotation", [0, 0, 0, 1])).as_matrix()
            basis *= node.get("scale", [1, 1, 1])
            offset = np.asarray(node.get("translation", [0, 0, 0]))
        rig.append((i, parents.get(i), indices.get(i), basis, offset))
    return rig, mapped


def _heights(rig, mapped, body):
    # Only propagate the vertical row of each world transform.
    world = {None: (np.array([0., 1., 0.]), 0.)}
    for i, parent, joint, basis, offset in rig:
        up, y = world[parent]
        height = y + up @ offset
        row = up @ basis
        if joint is not None and body is not None:
            rotations = Rotation.from_euler("XYZ", body[:, joint, :3]).as_matrix()
            row = np.einsum("...i,...ij->...j", row, rotations)
        world[i] = row, height
    return np.stack([world[mapped[side + part]][1] for side in ("left", "right")
                     for part in ("_foot", "_toe")], axis=-1)


def constrain(motion, path: Path, fps, *, preserve_trajectory=False):
    chains = _chains(path, path.stat().st_mtime_ns)
    if chains is None:
        return None
    body = motion["body_rotations"]
    limits = np.radians(np.asarray(list(BOUNDS.values())))
    before = body[:, :, :3].copy()
    np.clip(before, limits[:, :, 0], limits[:, :, 1], out=body[:, :, :3])
    limited = int(np.any(np.abs(body[:, :, :3]-before)>1e-5,axis=(1,2)).sum())
    root = motion["root_translation"]
    clearance = _heights(*chains, body) - _heights(*chains, None) + root[:, 1:2]
    if motion.get("running_cycle") and len(root) >= .5*fps:
        # A constant floor offset retains the flight phase and vertical bounce.
        bias = np.clip(np.percentile(clearance.min(axis=1), 15), 0, .25)
        root[:,1] -= bias
        clearance -= bias
    ik = {}
    if "contact_probability" in motion and len(root)>2:
        from .foot_ik import correct
        ik = correct(chains,motion,clearance,fps,limits,preserve_trajectory)
        clearance = _heights(*chains, body) - _heights(*chains, None) + root[:, 1:2]
    # Lift only on penetration. Preserve airborne frames and deliberate crouches.
    lift = np.maximum(0, -clearance.min(axis=1))
    root[:, 1] += lift
    clearance += lift[:, None]
    speed = np.abs(np.diff(clearance, axis=0, prepend=clearance[:1])) * fps
    contacts = ((clearance < 0.025) & (speed < 0.25)).astype(np.uint8)
    # Correct stationary drift only. Freezing a travelling root during stance
    # creates a teleport when support changes.

    if not preserve_trajectory and contacts.all() and not np.any(body[:, -8:, :3]):
        root[:, [0, 2]] = root[0, [0, 2]]
    motion["foot_contacts"] = contacts
    motion["body_mask"] = np.any(body != 0, axis=2).astype(np.uint8)
    return {"ik":ik, "max_lift_m": float(lift.max()), "limited_frames":limited}



def apply_keys(motion, keys):
    """Blend local rotation corrections, preserving the source animation between keys."""
    body = motion["body_rotations"]
    names = list(motion["canonical_joints"])
    groups = {}
    for key in keys:
        if key.joint not in names or key.joint not in BOUNDS or not 0 <= key.frame < len(body):
            raise ValueError("Invalid joint or frame")
        target = np.asarray(key.degrees)
        bounds = np.asarray(BOUNDS[key.joint])
        if not np.isfinite(target).all() or np.any(target < bounds[:, 0]) or np.any(target > bounds[:, 1]):
            raise ValueError("Joint angle outside editing limits")
        j = names.index(key.joint)
        groups.setdefault(j, {})[key.frame] = np.radians(target) - body[key.frame, j, :3]
    for j, points in groups.items():
        frames = sorted(points)
        values = np.stack([points[f] for f in frames])
        for axis in range(3):
            body[:, j, axis] += np.interp(np.arange(len(body)), frames, values[:, axis])
        limits = np.radians(BOUNDS[names[j]])
        np.clip(body[:, j, :3], limits[:, 0], limits[:, 1], out=body[:, j, :3])
    motion["body_mask"] = np.any(body != 0, axis=2).astype(np.uint8)
