"""Distill the rig solver into the upper-body head of the Gen 3 checkpoint."""
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from backend.services.gen3 import FAMILIES, UPPER, load, upper_head, upper_inputs
from backend.services.gen3_pose import articulate,read_rig
from backend.services.local_motion_model import _read_clip
from tools.audit_model import records, LOCAL_MODEL_PATH
from motionforge.core import dataset_signature


def fit(path,output,rig,data):
    torch.manual_seed(83)
    rng = np.random.default_rng(83)
    model = load(path,path.stat().st_mtime_ns,dataset_signature(data))
    device = next(model.parameters()).device
    print("Device",device,torch.cuda.get_device_name() if device.type=="cuda" else "",flush=True)
    train,valid,test = [],[],[]
    examples=[]
    skeleton = read_rig(rig)
    seen=set()
    for d in data:
        label = d["label"].strip().lower()
        family = next((k for k,v in FAMILIES.items() if label in v),None)
        if not family: continue
        pose,root = _read_clip(d["motion_path"])
        key = pose.tobytes()
        if key in seen: continue
        seen.add(key)
        fps = d.get("source_fps") or 30
        split = test if label in ("standard walk","waving gesture","jumping and landing in place") else train
        print(label,len(root),"held" if split is test else "train",flush=True)
        for aug in range(1 if split is test else (130 if family=="wave" else 26)):
            dest = valid if aug==25 else split
            rate = 1 if not aug else rng.uniform(.78,1.22)
            idx = np.minimum(len(root)-1,np.arange(0,len(root),rate))
            lo = idx.astype(int)
            hi = np.minimum(len(root)-1,lo+1)
            w = idx-lo
            angles = np.unwrap(pose[:,:,:3],axis=0)
            b = angles[lo]+(angles[hi]-angles[lo])*w[:,None,None]
            xyz = root[lo]+(root[hi]-root[lo])*w[:,None]
            if aug:
                b += gaussian_filter1d(rng.normal(0,.11,b.shape),2,axis=0)
                if family!="jump":
                    b[:,[9,10,29,30]] += rng.normal(0,.19,(1,4,3))
                if family=="wave" and aug>25:
                    b[:,[7,9,10,27,29,30]] += rng.normal(0,.4,(1,6,3))
                    if aug%2:
                        b[:,[7,9,10,27,29,30]] = b[:,[27,29,30,7,9,10]]*[1,-1,-1]
            if dest is test: examples.append((family,b,xyz,fps))
            target = b.copy()
            articulate(dict(body_rotations=target,root_translation=xyz),rig,dict(actions=[family]),fps)
            def rot(x): return R.from_euler("XYZ",x[:,UPPER].reshape(-1,3))
            y = (rot(b).inv()*rot(target)).as_rotvec().reshape(len(b),-1)
            dest.append((upper_inputs(model,b,xyz,fps,family,skeleton),torch.tensor(y,dtype=torch.float32,device=device)))
    def combine(rows): return [torch.cat(col) for col in zip(*rows)]
    x,y = combine(train)
    vx,vy = combine(valid)
    tx,ty = combine(test)
    scale = y.square().mean(0).sqrt().clamp_min(.025)
    head = upper_head().to(device)
    opt = torch.optim.AdamW(head.parameters(),lr=.004)
    best = float("inf")
    for epoch in range(220):
        for ids in torch.randperm(len(x),device=device).split(512):
            pred = head(x[ids])
            loss = (pred-y[ids]/scale).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = ((head(vx)-vy/scale)**2).mean().item()
            if score < best:
                best = score
                state = {k:v.clone() for k,v in head.state_dict().items()}
            if epoch%40==0: print(epoch,score,flush=True)
    head.load_state_dict(state)
    with torch.no_grad():
        def err(d): return float(torch.rad2deg(d.reshape(-1,3).norm(dim=1)).mean())
        for xx,yy in test:
            print("held",err(yy),err(head(xx)*scale-yy))
        metrics = dict(device=str(device),unique_clips=len(seen),frames=len(x),held_frames=len(tx),
                       baseline_deg=err(ty),learned_deg=err(head(tx)*scale-ty),validation=best)
    print(metrics,flush=True)

    with np.load(path) as old:
        arrays={k:old[k] for k in old.files if not k.startswith("pose")}
    arrays.update({"pose."+k:v.cpu().half().numpy() for k,v in state.items()})
    from backend.services.gen3 import learned_pose
    arrays["pose_scale"] = scale.cpu().numpy()
    np.savez_compressed(output,**arrays)
    fitted = load(output,output.stat().st_mtime_ns,dataset_signature(data))
    errors = []
    for (family,b,xyz,fps),(_,yy) in zip(examples,test):
        result = b.copy()
        learned_pose(fitted,dict(body_rotations=result,root_translation=xyz),dict(actions=[family]),fps,rig)
        truth = rot(b)*R.from_rotvec(yy.cpu().numpy().reshape(-1,3))
        errors.extend(np.degrees((truth.inv()*rot(result)).magnitude()))
        print(family,err(yy),np.mean(errors[-len(b)*len(UPPER):]))
    metrics["deployed_deg"] = float(np.mean(errors))
    print(metrics)
    if not metrics["deployed_deg"] < metrics["baseline_deg"]:
        raise ValueError("No gain on held clips")
    np.savez_compressed(output,**arrays,pose_metrics=json.dumps(metrics))


if __name__=="__main__":
    path = LOCAL_MODEL_PATH.with_name("gen3.npz")
    rig = next((path.parents[1]/"characters").glob("*/ch01.glb"))
    fit(path,path.with_name("gen3-candidate.npz"),rig,records())
