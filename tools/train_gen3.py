import json
import argparse
import tempfile
import numpy as np
import torch
from torch.nn import functional as F
from backend.services.gen3 import features, contact_targets, network, SCHEMA, WIDTH
from backend.services.local_motion_model import _read_clip
from backend.services.train_gen2 import prepare
from motionforge.core import _text_features, dataset_signature
from tools.audit_model import records, LOCAL_MODEL_PATH


def train(data,path,epochs=35):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.get_device_name() if device=="cuda" else device,flush=True)
    torch.manual_seed(25)
    torch.set_num_threads(3)
    rng = np.random.default_rng(25)
    _,tr,val,test = prepare(data,lambda *args:None)
    samples = [[],[],[]]
    for i,d in enumerate(data):
        body,root = _read_clip(d["motion_path"])
        fps = d.get("source_fps") or 30
        x = features(body,root,fps)
        c = contact_targets(body,root,fps)
        text = _text_features(d["label"]+" "+(d.get("description") or ""))
        for start in rng.integers(0,max(1,len(x)-47),size=min(3,1+len(x)//64)):
            idx = np.minimum(start+np.arange(48),len(x)-1)
            samples[0 if tr[i] else 1 if val[i] else 2].append(
                np.column_stack((x[idx],c[idx],np.broadcast_to(text,(48,96)))))
    training,valid,held = [torch.tensor(np.array(s),dtype=torch.float32,device=device) for s in samples]
    model = network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002)
    def loss(batch,noise):
        truth = batch[:,:,:WIDTH+3]
        noisy = truth+noise
        pred = model(torch.cat((noisy,batch[:,:,-96:]),2).transpose(1,2)).transpose(1,2)
        error = noisy+pred[:,:,:WIDTH+3]-truth
        contacts = F.binary_cross_entropy_with_logits(pred[:,:,-2:],batch[:,:,WIDTH+3:WIDTH+5])
        return error.abs().mean()+.35*error.diff(dim=1).abs().mean()+.2*error.diff(n=2,dim=1).abs().mean()+.01*contacts
    def noise(batch):
        x = batch[:,:,:WIDTH+3]
        return torch.randn_like(x)*.025 + (x.roll(1,1)+x.roll(-1,1)-2*x)*.06
    fixed = noise(valid)
    best = float("inf")
    for epoch in range(epochs):
        for ids in torch.randperm(len(training)).split(64):
            batch = training[ids]
            optimizer.zero_grad()
            loss(batch,noise(batch)).backward()
            optimizer.step()
        with torch.no_grad():
            score = loss(valid,fixed).item()
            if score < best:
                best = score
                state = {k:v.clone() for k,v in model.state_dict().items()}
                selected = epoch+1
        print(f"{10+85*(epoch+1)/epochs:.1f}% Gen 3 epoch {epoch+1} validation {score:.5f}",flush=True)
    model.load_state_dict(state)
    with torch.no_grad():
        metrics = dict(device=device,validation=best,test_loss=loss(held,noise(held)).item(),test_count=int(test.sum()))
    if not np.isfinite(metrics["test_loss"]):
        raise ValueError("Invalid checkpoint")
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        from pathlib import Path
        candidate = Path(tmp)/"candidate.npz"
        np.savez_compressed(candidate,**{k:v.cpu().half().numpy() for k,v in state.items()},schema=SCHEMA,
            signature=dataset_signature(data),best_epoch=selected,train_count=int(tr.sum()),
            validation_count=int(val.sum()),metrics=json.dumps(metrics))
        rig = next((path.parents[1]/"characters").glob("*/ch01.glb"),None)
        if rig is not None and {"normal walk","waving","jump up","standard walk","waving gesture","jumping and landing in place"} <= {d["label"].strip().lower() for d in data}:
            from tools.fit_gen3_pose import fit
            fitted = Path(tmp)/"fitted.npz"
            fit(candidate,fitted,rig,data)
            candidate = fitted
        candidate.replace(path)
    print(metrics)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--signature")
    args = parser.parse_args()
    data = records()
    if args.signature and dataset_signature(data)!=args.signature:
        raise ValueError("Dataset changed")
    train(data,LOCAL_MODEL_PATH.with_name("gen3.npz"))
