"""Conditional neural motion field. Runtime uses NumPy and SciPy only."""
from functools import lru_cache
import re
import numpy as np
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d

BASE=("idle","walk","backward","left","right","crouch","run","jump")
GEST=("none","wave","salute","cheer","clap","both")
HOLD=(("walk","wave"),("backward","salute"),("left","cheer"))

def features(base,gesture,p,q):
    # Per-word harmonic coordinates plus joint rhythm features.
    def encode(vocab,key,t):
        angles=t[:,None]*np.arange(1,9)*2*np.pi
        z=np.column_stack((np.ones(len(t))*2,np.sin(angles),np.cos(angles)))
        gate=np.eye(len(vocab))[vocab.index(key)]
        return (z[:,:,None]*gate).reshape(len(t),-1)
    return np.column_stack((encode(BASE,base,p),encode(GEST,gesture,q),
                            np.sin(2*np.pi*p)*np.sin(2*np.pi*q))).astype("f")


def parse(prompt):
    s=prompt.casefold().replace("ي","ی").replace("ك","ک").replace("\u200c"," ")
    def has(pattern):
        return bool(re.search(pattern,s))
    a="idle"
    if has(r"jump|پرش|بپر"): a="jump"
    elif has(r"crouch|خمیده|نشسته"): a="crouch"
    elif has(r"backward|backwards|عقب"): a="backward"
    elif has(r"run|jog|بدو|دویدن"): a="run"
    elif has(r"walk|step|راه|قدم|برو"):
        a="left" if has("left|چپ") else "right" if has("right|راست") else "walk"
    g="none"
    if has("salut|سلام نظامی"): g="salute"
    elif has("cheer|جشن|خوشحالی"): g="cheer"
    elif has("clap|کف بزن|دست بزن"): g="clap"
    elif has("wav|تکان|سلام"):
        g="both" if has("both|two hands|دو دست") else "wave"
    if a=="idle" and g=="none" and not has("idle|stand|ایستاده|بایست"):
        raise ValueError("Unsupported Gen 5 intent. Try walk while waving, or choose Gen 4.")
    pace=.75 if has("slow|آهسته|آرام") else 1.24 if has("fast|quick|سریع|تند") else 1.
    return a,g,pace


class Gen5:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f["schema"])!="motionforge.gen5.1": raise ValueError("Invalid Gen 5 weights")
            self.net={k:f[k].astype("f") for k in ("mu","sd","periods","travel","0.weight","0.bias","2.weight","2.bias","4.weight","4.bias")}

    def generate(self,prompt,duration=4,fps=30,seed=0,loop=False):
        if not 0<duration<=60 or not 1<=fps<=120: raise ValueError("Invalid duration or frame rate")
        a,g,pace=parse(prompt)
        rng=np.random.default_rng(seed)
        n=max(1,round(duration*fps))
        t=np.arange(n)/fps
        w=self.net
        def phase(period,cyclic,rate):
            v=t*rate/period
            if loop and cyclic and n>1:
                return np.linspace(0,max(1,round(v[-1])),n)
            return v if cyclic else np.minimum(v,.996)
        gait=a not in ("idle","jump")
        p=phase(w["periods"][BASE.index(a)],gait,pace)
        q=phase(w["periods"][len(BASE)+GEST.index(g)-1],g in ("wave","clap"),pace*rng.uniform(.94,1.06)) if g!="none" else np.zeros(n)
        x=features(a,g,p,q)
        for k in ("0","2","4"):
            x=x@w[k+".weight"].T+w[k+".bias"]
            if k!="4": x*=expit(x)
        output=gaussian_filter1d(x*w["sd"]+w["mu"],max(.45,.024*fps),axis=0,mode="nearest")
        body=output[:,:165].reshape(n,55,3)
        root=output[:,165:]/5
        root-=root[:1].copy()
        root+=p[:,None]*w["travel"][BASE.index(a)]
        if loop and n>1:
            k=min(n,max(2,round(fps*.16)))
            body[-k:]+=np.linspace(0,1,k)[:,None,None]*(body[0]-body[-1])
        return (body+np.pi)%(2*np.pi)-np.pi,root,dict(actions=[a+" + "+g if g!="none" else a],starts=[0],gait=gait)


@lru_cache(maxsize=1)
def load(path,stamp):
    return Gen5(path)
