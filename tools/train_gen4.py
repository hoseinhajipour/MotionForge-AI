"""Fit a compact separable linear motion decoder and action embeddings on CUDA."""
import numpy as np
from scipy.spatial.transform import Rotation
from tools.audit_model import records,LOCAL_MODEL_PATH
from backend.services.local_motion_model import _read_clip
from backend.services.plan_gen3 import sample
from backend.services.gen3_pose import articulate
from concurrent.futures import ThreadPoolExecutor
import json,torch

def prepare(data,rig):
    def encode(d):
        b,r=_read_clip(d["motion_path"])
        fps=d.get("source_fps") or 30
        seconds=max(1,len(b)-1)/fps
        b=b[:,:,:3].copy()
        if d["label"].lower() in ("normal walk","walking","walk","walking forward","waving","jump up"):
            articulate(dict(body_rotations=b,root_translation=r),rig,dict(actions=[d["label"]]),fps)
        b,r=sample(b,r,64)
        b=np.unwrap(b,axis=0)
        b-=2*np.pi*np.round(b.mean(0)/(2*np.pi))
        travel=r[-1]-r[0]
        r=r-r[0]-np.linspace(0,1,64)[:,None]*travel
        return np.column_stack((b.reshape(64,-1),r*4)).astype('f'),travel,seconds
    rows=[]
    with ThreadPoolExecutor(8) as pool:
        for i,row in enumerate(pool.map(encode,data)):
            rows.append(row)
            if i%200==0:print(i,flush=True)
    x,travel,seconds=map(np.asarray,zip(*rows))
    return x,travel,seconds


def train(x,travel,seconds,labels,path):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required for training")
    print(torch.cuda.get_device_name(),len(x),flush=True)
    torch.manual_seed(404)
    target=torch.tensor(x,device="cuda")
    mean=target.mean((0,1))
    centered=target-mean
    def basis(a,k):
        return torch.linalg.eigh(a.T@a)[1][:,-k:].flip(1).contiguous()
    space=basis(centered.flatten(0,1),72)
    time=basis(centered.transpose(1,2).reshape(-1,64),24)
    latent=(time.T @ centered) @ space
    scale=latent.std(0).clamp_min(.002)
    latent=torch.nn.Parameter(latent/scale)
    decoder=torch.nn.Sequential(torch.nn.Linear(72,96),torch.nn.SiLU(),torch.nn.Linear(96,168)).cuda()
    torch.nn.init.zeros_(decoder[-1].weight)
    torch.nn.init.zeros_(decoder[-1].bias)
    opt=torch.optim.AdamW([dict(params=decoder.parameters(),lr=.001),dict(params=[latent],lr=.012)],weight_decay=0.)
    def decode(code):
        y=time @ (code*scale)
        return y @ space.T+mean+decoder(y)
    weight=torch.ones(168,device="cuda")
    weight[-27:]=2
    for epoch in range(75):
        if epoch in (45,65):
            for group in opt.param_groups: group['lr']*=.3
        total=0
        for ids in torch.randperm(len(x),device="cuda").split(128):
            z=latent[ids]
            unit=z.detach().abs().amax(1,keepdim=True).clamp_min(.001)/127
            err=(decode(z+(torch.rand_like(z)-.5)*unit)-target[ids])*weight
            loss=err.abs().mean()+.3*err.diff(dim=1).abs().mean()+.1*err.diff(n=2,dim=1).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total+=loss.detach()*len(ids)
        if epoch%10==0: print(epoch,float(total/len(x)),flush=True)
    with torch.no_grad():
        unit=latent.abs().amax(1,keepdim=True).clamp_min(.001)/127
        codes=(latent/unit).round().clamp(-127,127).to(torch.int8)
        rec=decode(codes.float()*unit)
        if not rec.isfinite().all(): raise ValueError("Invalid decoder")
        error=float((rec-target).abs().mean())
        print("Reconstruction MAE",error,flush=True)
        arrays=dict(space=space,time=time,mean=mean,scale=scale,unit=unit,w1=decoder[0].weight,
                    b1=decoder[0].bias,w2=decoder[2].weight,b2=decoder[2].bias)
        path.parent.mkdir(exist_ok=True,parents=True)
        out=path.with_suffix(".tmp.npz")
        np.savez_compressed(out,**{k:v.detach().cpu().half().numpy() for k,v in arrays.items()},
             codes=codes.cpu().numpy(),travel=travel.astype('f'),seconds=seconds.astype('f'),
             labels=labels,schema="motionforge.gen4.1",mae=error,epochs=75)
        out.replace(path)
        print(path,path.stat().st_size)


if __name__=="__main__":
    import sys
    if "--prepared" in sys.argv:
        with np.load("storage/run/gen4-train.npz") as z:
            train(z["x"],z["travel"],z["seconds"],z["labels"],LOCAL_MODEL_PATH.with_name("gen4.npz"))
    else:
        data=records()
        rig=next((LOCAL_MODEL_PATH.parents[1]/"characters").glob("*/ch01.glb"))
        train(*prepare(data,rig),[d["label"] for d in data],LOCAL_MODEL_PATH.with_name("gen4.npz"))
