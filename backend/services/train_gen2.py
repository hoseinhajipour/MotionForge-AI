"""Train only on local clips. PyTorch is imported only by the training worker."""
import hashlib
import json
from pathlib import Path
import numpy as np
from motionforge.gen2 import (DIM, STEPS, WIDTH, HEADS, LAYERS, MAIN, CHANNELS, SCHEMA,
                              words, encode_text, tokenize)
from motionforge.core import dataset_signature
from backend.services.local_motion_model import _read_clip
from rigging.constraints import BOUNDS


def prepare(data, report):
    if len(data)<12:
        raise ValueError("Gen 2 requires at least 12 clips for training and evaluation.")
    frames = np.empty((len(data),STEPS,DIM), np.float32)
    parents = list(range(len(data)))
    seen = {}
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i,d in enumerate(data):
        body,offset = _read_clip(d["motion_path"],STEPS)
        frames[i,:,:-3] = body.reshape(STEPS,-1)
        frames[i,:,-3:] = offset-offset[0]
        for key in (tuple(words(d["label"])),hashlib.sha256(frames[i].tobytes()).digest()):
            parents[root(i)] = root(seen.setdefault(key,i))
        if i%100==0:
            report(.1*i/len(data),"Reading local motion clips")
    groups = np.array([root(i) for i in range(len(data))])
    rng = np.random.default_rng(2026)
    unique = rng.permutation(np.unique(groups))
    if len(unique)<5:
        raise ValueError("Need five distinct groups of motion and text.")
    size = max(1,len(unique)//10)
    test = np.isin(groups,unique[:size])
    valid = np.isin(groups,unique[size:2*size])
    train = ~(test|valid)
    return frames,train,valid,test


def codebook(train):
    # Lloyd updates in radians, restricted to the 22 main body joints.
    pool = train.reshape(-1,DIM)
    rng = np.random.default_rng(42)
    sample = pool[rng.choice(len(pool),min(16000,len(pool)),replace=False)]
    k = min(192,max(8,len(pool)//16))
    centres = sample[rng.choice(len(sample),k,replace=False)].copy()
    for _ in range(12):
        ids = tokenize(sample,centres)
        counts = np.bincount(ids,minlength=k)
        means = np.zeros_like(centres)
        np.add.at(means,ids,sample)
        active = counts>0
        centres[active] = means[active]/counts[active,None]
    return centres


def make_network(vocab_size, k):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(WIDTH)
            self.qkv = nn.Linear(WIDTH, WIDTH*3)
            self.attn = nn.Linear(WIDTH, WIDTH)
            self.norm2 = nn.LayerNorm(WIDTH)
            self.up = nn.Linear(WIDTH, WIDTH*2)
            self.down = nn.Linear(WIDTH*2, WIDTH)

        def forward(self,x):
            batch = x.shape[0]
            q,k,v = self.qkv(self.norm1(x)).reshape(batch,STEPS,3,HEADS,-1).permute(2,0,3,1,4)
            attended = F.scaled_dot_product_attention(q,k,v)
            x = x+self.attn(attended.transpose(1,2).reshape(batch,STEPS,WIDTH))
            return x+self.down(F.silu(self.up(self.norm2(x))))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.text = nn.Linear(vocab_size,WIDTH,bias=False)
            nn.init.normal_(self.text.weight,std=.25)
            self.token = nn.Embedding(k+1,WIDTH)
            nn.init.normal_(self.token.weight,std=.20)
            self.position = nn.Parameter(.2*torch.randn(STEPS,WIDTH))
            self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
            self.norm = nn.LayerNorm(WIDTH)
            self.classify = nn.Linear(WIDTH,k)
            self.decode = nn.Linear(WIDTH,DIM)

        def forward(self, caption, tokens):
            x = self.text(caption)[:,None,:]+self.position+self.token(tokens)
            h = self.norm(self.blocks(x))
            return self.classify(h),self.decode(h)
    return Network()


def train(data, path, report, epochs=40, prepared=None):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(2026)
    torch.set_num_threads(3)
    sig = dataset_signature(data)
    if prepared:
        with np.load(prepared,allow_pickle=False) as cache:
            if str(cache["signature"])!=sig or list(cache["ids"])!=[d["id"] for d in data]:
                raise ValueError("Prepared dataset is out of date")
            frames,tr,val,test,centres = (cache[k] for k in ("frames","train","valid","test","centres"))
    else:
        frames,tr,val,test = prepare(data,report)
        report(.10,"Learning motion tokens")
        centres = codebook(frames[tr])
    tokens = torch.from_numpy(tokenize(frames,centres))
    labels = [" ".join(p for p in (d["label"], d.get("description", "")) if p) for d in data]
    vocab = {w:i for i,w in enumerate(sorted({w for j in np.flatnonzero(tr) for w in words(labels[j])}))}
    if not vocab:
        raise ValueError("No motion words in training labels")
    text = torch.from_numpy(np.stack([encode_text(label,vocab) for label in labels]))
    y = torch.from_numpy(frames)
    training = y[tr]
    mean = training.mean((0,1))
    scale = training.std((0,1)).clamp(.12,1.5)
    del training
    bounds = torch.deg2rad(torch.tensor(list(BOUNDS.values()),dtype=torch.float32)).reshape(-1,2)
    weights = torch.full((DIM,),.15)
    weights[CHANNELS] = 1.
    weights[-3:] = 2.
    net = make_network(len(vocab),len(centres))
    opt = torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
    indices = torch.from_numpy(np.flatnonzero(tr))
    best = float("inf")
    mask_id = len(centres)
    best_epoch = 0
    history = []
    for epoch in range(epochs):
        net.train()
        for ids in indices[torch.randperm(len(indices))].split(48):
            desired = tokens[ids]
            # Half the examples have no pose hints, as in text-only generation.
            mask = torch.rand(desired.shape) < (.3+1.4*torch.rand(len(ids),1))
            hints = desired.masked_fill(mask,mask_id)
            logits,raw = net(text[ids], hints)
            pred = raw*scale+mean
            diff = (pred-y[ids])/scale
            pose = (F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction="none")*weights).mean()
            velocity = (diff.diff(dim=1).abs()*weights).mean()
            angles = pred[:,:,:-3]
            violation = (angles-angles.clamp(bounds[:,0],bounds[:,1])).square().mean()
            # Penalize abrupt changes in angular velocity and root acceleration.
            angular = pred[:,:,:-3].reshape(len(ids),STEPS,-1,3)
            angular_delta = angular[:,1:] - angular[:,:-1]
            angular_velocity = torch.atan2(torch.sin(angular_delta), torch.cos(angular_delta))
            angular_acceleration = (angular_velocity[:,1:] - angular_velocity[:,:-1]).abs()
            jitter = pred[:,:,-3:].diff(n=2,dim=1).abs().mean()
            ce = F.cross_entropy(logits[mask],desired[mask])
            smooth = angular_acceleration.mean()
            loss = pose + .09*velocity + .045*ce + 2*violation + .025*smooth + .035*jitter
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            validation = torch.from_numpy(np.flatnonzero(val))
            logits,out = net(text[validation],torch.full_like(tokens[validation],mask_id))
            absolute = (out*scale+mean-y[validation]).abs()
            score = float(absolute[:,:,CHANNELS].mean()+.25*absolute[:,:,-3:].mean())
            history.append(score)
            if score < best:
                best = score
                best_epoch = epoch+1
                state = {k:v.detach().numpy().copy() for k,v in net.state_dict().items()}
        if epoch==0 or (epoch+1)%5==0:
            with path.with_suffix(".resume").open("wb") as snap:
                np.savez(snap,**state,centres=centres,mean=mean.numpy(),scale=scale.numpy(),
                         vocab=np.asarray(list(vocab)),schema=SCHEMA,signature=sig,
                         bounds=bounds.numpy(),train_count=int(tr.sum()),validation_count=int(val.sum()),
                         test_count=int(test.sum()),best_epoch=best_epoch,history=np.asarray(history))
        report(.14+.80*(epoch+1)/epochs, f"Gen 2 · epoch {epoch+1}/{epochs} · validation {score:.4f}")
        if epoch+1-best_epoch >= 10:
            break
    if not np.isfinite(best):
        raise ValueError("Divergent training")
    path.parent.mkdir(parents=True,exist_ok=True)
    artifact = dict(**state,centres=centres,mean=mean.numpy(),scale=scale.numpy(),
                    vocab=np.asarray(list(vocab)),schema=SCHEMA,signature=sig,
                    bounds=bounds.numpy(),train_count=int(tr.sum()),validation_count=int(val.sum()),
                    test_count=int(test.sum()),best_epoch=best_epoch,history=np.asarray(history))
    import tempfile
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp)/"candidate.npz"
        np.savez_compressed(candidate,**artifact)
        report(.96,"Evaluating held-out clips")
        from backend.services.eval_gen2 import evaluate
        stats = evaluate(candidate, data, frames, test)
        np.savez_compressed(candidate,**artifact,metrics=json.dumps(stats))
        candidate.replace(path)
        path.with_suffix('.resume').unlink(missing_ok=True)
    report(1.,f"Gen 2 ready · {int(tr.sum())} training clips")
    return stats

