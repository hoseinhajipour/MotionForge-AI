"""Evaluate temporal restoration on the same held-out clips and fixed noise."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from backend.services.gen25 import refine,quality
from backend.services.local_motion_model import _read_clip
from backend.services.train_gen2 import prepare
from tools.audit_model import records,LOCAL_MODEL_PATH
from motionforge.gen2 import MAIN,Gen2
from motionforge.core import dataset_signature


def audit():
    import torch
    torch.set_num_threads(3)
    path = LOCAL_MODEL_PATH.with_name("gen25.npz")
    data = records()
    guided = Gen2(path.with_name("gen2.npz"),dataset_signature(data))
    _,_,_,test = prepare(data,lambda *a:None)
    rng = np.random.default_rng(25)
    rows = []
    for i in np.flatnonzero(test):
        d = data[i]
        pose,root = _read_clip(d["motion_path"])
        fps = d["source_fps"] or 30
        def rot(x):
            return Rotation.from_euler("XYZ",x[:,MAIN].reshape(-1,3))
        truth = rot(pose)
        def error(x):
            return float(np.degrees((truth.inv()*rot(x)).magnitude()).mean())
        noisy = pose.copy()
        noisy[:,MAIN] += rng.normal(0,.025,noisy[:,MAIN].shape)
        baseline = error(noisy)
        old,_ = guided.guided(d["label"],len(noisy),(noisy,root))
        accel = quality(noisy,root,fps)["joint_accel"]
        refine(path,data,d["label"],noisy,root.copy(),fps)
        restored = error(noisy)
        clean = pose.copy()
        refine(path,data,d["label"],clean,root.copy(),fps)
        rows.append([baseline,restored,accel,quality(noisy,root,fps)["joint_accel"],error(clean),
                     error(old),quality(old,root,fps)["joint_accel"]])
    with np.load(path,allow_pickle=False) as net:
        result = dict(schema=str(net["schema"]),signature=str(net["signature"]),
                      epoch=int(net["best_epoch"]),train=int(net["train_count"]),
                      validation=int(net["validation_count"]),test=len(rows),
                      task="Matched reference restoration with Gaussian Euler noise, sigma 0.025 rad. Equal clip weights.",
                      **dict(zip(["noisy_deg","restored_deg","noisy_accel_rad_s2","restored_accel_rad_s2",
                                  "clean_pose_change_deg","gen2_guided_deg","gen2_guided_accel_rad_s2"],
                                 np.mean(rows,axis=0).tolist())))
    print(result)
    Path("docs/gen25-audit.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    audit()
