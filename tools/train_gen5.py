"""Train a prompt-conditioned implicit motion field, withholding three joint intents."""
import numpy as np
import torch
from torch import nn
from scipy.ndimage import gaussian_filter1d
from motionforge.gen5 import BASE,GEST,HOLD,features
from tools.audit_model import records,LOCAL_MODEL_PATH
from backend.services.local_motion_model import _read_clip
from backend.services.gen3_pose import articulate

SOURCES=("standing idle","normal walk","walking backwards","walking left","walking right",
         "crouched walk","run forward","jump up","waving","formal military salute",
         "cheering with two fists pump","clap while standing","waving with both hands")

def train():
    data=records()
    rig=next((LOCAL_MODEL_PATH.parents[1]/"characters").glob("*/ch01.glb"))
    rng=np.random.default_rng(501)
    torch.manual_seed(501)
    print(torch.cuda.get_device_name(),flush=True)
    samples={}
    periods=[];travel=[]
    for key,label in zip(BASE+GEST[1:],SOURCES):
        d=[x for x in data if x["label"].lower()==label][1 if key=="backward" else 0]
        b,r=_read_clip(d["motion_path"])
        b=b.copy()
        fps=d.get("source_fps") or 30
        if key in ("walk","wave","jump"):
            articulate(dict(body_rotations=b,root_translation=r),rig,dict(actions=[label]),fps)
        if key=="salute":
            relaxed=b.copy()
            articulate(dict(body_rotations=relaxed,root_translation=r),rig,dict(actions=["wave"]),fps)
            b[:,7:27]=relaxed[:,7:27]
        seconds=(len(b)-1)/fps
        drift=r[-1]-r[0]
        if key in BASE: travel.append(drift)
        periods.append(seconds)
        angles=np.unwrap(b,axis=0)
        angles-=2*np.pi*np.round(angles.mean(axis=0)/(2*np.pi))
        z=np.column_stack((angles.reshape(len(b),-1),(r-r[0]-np.linspace(0,1,len(b))[:,None]*drift)*5))
        if key not in ("jump","salute","both","cheer","idle","clap"):
            z[-1]=z[0]
        if key in ("cheer","salute","both"):
            z[:,21:141]=gaussian_filter1d(z[:,21:141],1.6,axis=0,mode="wrap")
        samples[key]=gaussian_filter1d(z,.55,axis=0)
        print(key,len(b),seconds,flush=True)
    def sample(k,t):
        z=samples[k]
        phase=t*(len(z)-1)
        lo=phase.astype(int)
        return z[lo]+(z[np.minimum(lo+1,len(z)-1)]-z[lo])*(phase-lo)[:,None]
    trainrows=[];held=[]
    for a in BASE:
        for g in GEST:
            p,q=rng.random((2,640))
            x=features(a,g,p,q)
            y=sample(a,p)
            if g!="none":
                upper=sample(g,q)
                # Synthetic supervision only. Inference predicts all joints together.
                y[:,21:141]=upper[:,21:141]
                y[:,6:21]=.62*y[:,6:21]+.38*upper[:,6:21]
                y[:,10]+=.04*np.sin(2*np.pi*p)*np.sin(2*np.pi*q)
            (held if (a,g) in HOLD else trainrows).append((x,y))
    def batch(rows):
        return [torch.tensor(np.concatenate(v),dtype=torch.float32,device="cuda") for v in zip(*rows)]
    x,y=batch(trainrows);vx,vy=batch(held)
    mu=y.mean(0);sd=y.std(0).clamp_min(.08)
    model=nn.Sequential(nn.Linear(x.shape[1],192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,168)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    for epoch in range(250):
        if epoch in (135,210):
            for group in opt.param_groups: group["lr"]*=.25
        for ids in torch.randperm(len(x),device="cuda").split(1024):
            err=model(x[ids])-(y[ids]-mu)/sd
            loss=err.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch%50==0:print(epoch,float(loss.detach()),flush=True)
    with torch.no_grad():
        err=(model(vx)*sd+mu-vy).abs()
        print("held MAE",err[:,:165].mean().item(),flush=True)
        assert err.isfinite().all()
        weights={k:v.cpu().half().numpy() for k,v in model.state_dict().items()}
        np.savez_compressed(LOCAL_MODEL_PATH.with_name("gen5.npz"),**weights,mu=mu.cpu().numpy(),
            sd=sd.cpu().numpy(),periods=periods,travel=travel,schema="motionforge.gen5.1",
            sources=SOURCES,frames=len(x),epochs=250)
if __name__=="__main__":train()
