"""MotionForge Gen 2: NumPy-only inference for a masked motion transformer."""
from pathlib import Path
import numpy as np
from .core import _tokens, _resample, _sequence, _split_actions
from .skeleton import CANONICAL_JOINTS

STEPS = 32
ANCHORS = (STEPS+2)//3
WIDTH = 96
HEADS = 4
LAYERS = 2
DIM = 3 * len(CANONICAL_JOINTS) + 3
SCHEMA = "motionforge.masked.v2.2"
MAIN = [i for i, name in enumerate(CANONICAL_JOINTS)
        if name not in ("root","left_shoulder","right_shoulder") and not name[-1].isdigit()]
CHANNELS = [i*3+j for i in MAIN for j in range(3)]


def _unwrap_rotations(values):
    """Choose the nearest Euler representation across frames to remove 2π seams."""
    result = np.asarray(values, np.float32).copy()
    if len(result) < 2:
        return result
    result = np.unwrap(result.astype(np.float64), axis=0).astype(np.float32)
    return result


def words(text):
    # Preserve directional transitions even though the shared tokenizer is a set.
    tokens = sorted(_tokens(text) - {"person","someone","please","first","then","while","on"})
    if "stand" in tokens and "sit" in tokens:
        tokens.append("to_sit" if text.lower().find("stand") < text.lower().find("sit") else "to_stand")
    return tokens


def encode_text(text, vocab):
    ids = [vocab[w] for w in words(text) if w in vocab]
    x = np.zeros(len(vocab),np.float32)
    if ids:
        x[ids] = 1/np.sqrt(len(ids))
    return x


def tokenize(poses, centres):
    """Nearest learned code for every frame. Input shape [..., 168]."""
    x = poses[...,CHANNELS].reshape(-1,len(CHANNELS))
    c = centres[:,CHANNELS].copy(order="C")
    cost = (c*c).sum(1)
    result = np.empty(len(x), np.int64)
    for i in range(0,len(x),1024):
        result[i:i+1024] = np.argmin(cost - 2*(x[i:i+1024]@c.T),axis=1)
    return result.reshape(poses.shape[:-1])


class Gen2:
    """Load an immutable, pickle-free CPU checkpoint once per process."""
    def __init__(self,path,signature=None):
        with np.load(path,allow_pickle=False) as archive:
            if str(archive["schema"]) != SCHEMA:
                raise ValueError("Unsupported Gen 2 checkpoint")
            self.signature = str(archive["signature"])
            if signature is not None and signature != self.signature:
                raise ValueError("Dataset changed. Update Gen 2 first.")
            self.vocab = {str(w):i for i,w in enumerate(archive["vocab"])}
            self.weights = {name:archive[name] for name in archive.files if "." in name or
                            name in ("position","mean","scale","centres","bounds")}
        if any(not np.isfinite(a).all() for a in self.weights.values()):
            raise ValueError("Non-finite model tensors")

    def text(self,prompt):
        return encode_text(prompt,self.vocab)

    def forward(self,text,ids):
        w = self.weights
        def linear(x,name):
            return x@w[name+".weight"].T+w[name+".bias"]
        def norm(x,name):
            z = x-x.mean(-1,keepdims=True)
            return z/np.sqrt((z*z).mean(-1,keepdims=True)+1e-5)*w[name+".weight"]+w[name+".bias"]
        x = text@w["text.weight"].T+w["position"]+w["token.weight"][ids]
        for i in range(LAYERS):
            prefix = f"blocks.{i}."
            qkv = linear(norm(x,prefix+"norm1"),prefix+"qkv")
            q,k,v = qkv.reshape(STEPS,3,HEADS,-1).transpose(1,2,0,3)
            scores = (q@k.transpose(0,2,1))*np.float32((WIDTH//HEADS)**-.5)
            attention = np.exp(scores-scores.max(-1,keepdims=True))
            values = (attention/attention.sum(-1,keepdims=True))@v
            x += linear(values.transpose(1,0,2).reshape(STEPS,WIDTH),prefix+"attn")
            z = linear(norm(x,prefix+"norm2"),prefix+"up")
            x += linear(z/(1+np.exp(-np.clip(z,-50,50))),prefix+"down")
        x = norm(x,"norm")
        return linear(x,"classify"),linear(x,"decode")*w["scale"]+w["mean"]

    def predict(self,prompt,n,allow_unknown=False):
        text = self.text(prompt)
        if not text.any() and not allow_unknown:
            raise ValueError("No known Gen 2 action words. Try a shorter prompt or the library.")
        k = len(self.weights["centres"])
        ids = np.full(STEPS,k,np.int64)
        logits,coarse = self.forward(text,ids)
        # Fill confident anchors before decoding the remaining sequence.
        prob = np.exp(logits-logits.max(-1,keepdims=True))
        confidence = 1/prob.sum(1)
        anchors = np.argsort(confidence)[-ANCHORS:]
        ids[anchors] = logits[anchors].argmax(1)
        _,fine = self.forward(text,ids)
        y = .4*coarse+.6*fine
        if not np.isfinite(y).all():
            raise ValueError("Invalid Gen 2 output")
        y[:,-3:] -= y[0,-3:].copy()
        bounds = self.weights["bounds"]
        y[:,:-3] = np.clip(y[:,:-3],bounds[:,0],bounds[:,1])
        y = _resample(y,n)
        y[:,:-3] = _unwrap_rotations(y[:,:-3])
        return y[:,:-3].reshape(n,-1,3),y[:,-3:]

    def guided(self, prompt, n, reference):
        """Condition on sparse reference poses. Reference is a body/root pair in radians/metres."""
        body, root = reference
        if body.shape[1:] != (len(CANONICAL_JOINTS),3) or root.shape != (len(body),3):
            raise ValueError("Invalid guide dimensions")
        if not np.isfinite(body).all() or not np.isfinite(root).all():
            raise ValueError("Invalid guide values")
        # Keep the original time resolution and interpolate across angle seams.
        angles = _unwrap_rotations(body).reshape(len(body), -1)
        guide = np.column_stack((angles, root))
        y = _resample(guide, STEPS)
        anchors = np.unique(np.r_[0:STEPS:2, STEPS-1])
        centres = self.weights["centres"]
        ids = np.full(STEPS, len(centres), np.int64)
        ids[anchors] = tokenize(y[anchors], centres)
        _, decoded = self.forward(self.text(prompt), ids)
        # Only transfer low-frequency pose corrections. Alternating exact and
        # predicted samples introduced a sawtooth, especially on the hip height.
        residual = (decoded[:, :-3] - y[:, :-3] + np.pi) % (2*np.pi) - np.pi
        residual = np.clip(residual, -.12, .12)
        for _ in range(3):
            padded = np.pad(residual, ((1,1),(0,0)), mode="edge")
            residual = (padded[:-2] + 2*residual + padded[2:]) * .25
        residual[anchors] = 0
        out = _resample(guide, n)
        out[:, :-3] += .04 * _resample(residual, n)
        low, high = self.weights["bounds"].T
        wrapped = (out[:, :-3] + np.pi) % (2*np.pi) - np.pi
        return np.clip(wrapped, low, high).reshape(n,-1,3), out[:, -3:]

    def compose(self,prompt,duration,fps,speed=1.):
        # Virtual labels let the shared timeline planner call the network for
        # each segment without looking up any captured animation files.
        parts = _split_actions(prompt)
        labels = parts+["standing to sitting transition","drinking"]
        clips = [dict(id=None,label=label,motion_path=label) for label in labels]
        # Duration controls the number of animation frames. Playback speed is
        # applied by the caller through playback FPS, so it must not also time
        # stretch the generated poses here.
        result = _sequence(prompt,clips,duration,fps,1.,self.predict)
        if result is None:
            return (*self.predict(prompt,max(1,round(duration*fps))),None)
        return result

    def generate(self,prompt,duration=4.,fps=30,*,root_motion=True,reference=None):
        if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>4096:
            raise ValueError("Expected 1–4096 characters")
        if not isinstance(fps,int) or not 1<=fps<=120 or not 0<duration<=60:
            raise ValueError("Expected 1–120 fps and duration in (0,60]")
        n = max(1,round(duration*fps))
        if reference is not None:
            body,root = self.guided(prompt,n,reference)
        else:
            body,root,_ = self.compose(prompt,duration,fps)
        if not root_motion:
            root[:,[0,2]]=0
        return dict(schema="motionforge.motion.v1",fps=fps,source="gen2-guided" if reference is not None else "gen2",
                    canonical_joints=np.asarray(CANONICAL_JOINTS),root_translation_units="meters",
                    rotation_format="intrinsic XYZ radians, bind-relative",rotations_xyz=body,root_translation=root)

