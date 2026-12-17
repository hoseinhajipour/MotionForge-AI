"""MotionForge inference. No web server, Blender, or database required."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import json
import numpy as np

from .core import _J, _TARGET, _best_dataset, _phases, _text_features, _resample, _sequence
from .skeleton import CANONICAL_JOINTS

# This checkpoint was audited against all 2317 source files. Other legacy
# checkpoints must specify units explicitly because the old format omitted them.
_CM_SIGNATURE = "cbc9db5e5e69d134dac9e920e2f0f49535809dcf52d7cf8ec84398faff4bbc9d"
_SHAPES = {"w1": (105,96), "b1": (96,), "w2": (96,_TARGET), "b2": (_TARGET,),
           "target_mean": (_TARGET,), "target_scale": (_TARGET,)}


def load_weights(path, signature=None, legacy_units=None):
    with np.load(path, allow_pickle=False) as data:
        actual = str(data["signature"].item())
        if signature is not None and actual != signature:
            raise ValueError("Dataset changed. Retrain the local model.")
        version = int(data.get("format_version", 1))
        if version not in (1, 2):
            raise ValueError("Unsupported model version")
        weights = {}
        for name, shape in _SHAPES.items():
            value = data[name].astype(np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid parameter: {name}")
            weights[name] = value
        if np.any(weights["target_scale"] <= 0):
            raise ValueError("Invalid target scale")
        if version == 1:
            units = legacy_units or ("cm" if actual == _CM_SIGNATURE else None)
            if units not in {"cm", "m"}:
                raise ValueError("Specify legacy_units='cm' or 'm' for this legacy model.")
            if units == "cm":
                for name in ("target_scale", "target_mean"):
                    weights[name][-3:] *= .01
    return weights, version, actual


def features(prompt, frames, version):
    text = _text_features(prompt, legacy=version == 1)
    if not text.any():
        raise ValueError("Enter a motion description.")
    x = np.empty((frames, 105), np.float32)
    x[:, :96] = text
    x[:, 96:] = _phases(frames)
    return x


def _forward(weights, x):
    w = weights
    bias = x[0, :96] @ w["w1"][:96] + w["b1"]
    hidden = np.tanh(x[:, 96:] @ w["w1"][96:] + bias)
    output = (hidden @ w["w2"] + w["b2"]) * w["target_scale"] + w["target_mean"]
    if not np.isfinite(output).all():
        raise ValueError("Invalid model predictions.")
    return output[:, :-3].reshape(-1, _J, 3), output[:, -3:]


def predict_file(path, signature, prompt, frames):
    weights, version, _ = load_weights(path, signature)
    return _forward(weights, features(prompt, frames, version))


class MotionModel:
    """Reusable CPU model with an optional, lazily read clip bank."""

    def __init__(self, path, library=None, *, legacy_units=None):
        self.weights, self.version, self.signature = load_weights(path, legacy_units=legacy_units)
        self.library = Path(library) if library else None
        self.clips = []
        if self.library:
            with ZipFile(self.library) as archive:
                manifest = json.loads(archive.read("index.json"))
            if manifest.get("schema") != "motionforge.bank.v1" or manifest["signature"] != self.signature:
                raise ValueError("Clip bank and checkpoint do not match")
            self.clips = manifest["clips"]

    def _clip(self, name, frames):
        with ZipFile(self.library) as archive:
            clip = np.load(BytesIO(archive.read(name)), allow_pickle=False)
        if clip.ndim != 2 or clip.shape[1] != _TARGET or not np.isfinite(clip).all():
            raise ValueError("Invalid clip")
        sampled = _resample(clip, frames)
        return sampled[:, :-3].reshape(frames, _J, 3), sampled[:, -3:]

    def generate(self, prompt, duration=4., fps=30, *, mode="auto", root_motion=True):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
            raise ValueError("Expected 1–4096 characters")
        if not isinstance(fps, int) or not 1 <= fps <= 120 or not 0 < duration <= 60:
            raise ValueError("Expected 1–120 fps and duration in (0,60]")
        if mode not in ("auto", "library", "neural"):
            raise ValueError("Unknown inference mode")
        n = max(1, round(duration*fps))
        label, source = "", "neural"
        use_bank = self.clips and mode != "neural"
        sequence = _sequence(prompt, self.clips, duration, fps, 1, self._clip) if use_bank else None
        clip = _best_dataset(prompt, self.clips)[0] if use_bank and not sequence else None
        if sequence:
            body, root, timeline = sequence
            label = " → ".join(timeline.get("actions", ["Stand","Sit","Drink"]))
            source = "sequence"
        elif clip:
            label, source = clip["label"], "library"
            body, root = self._clip(clip["motion_path"], n)
        elif mode == "library":
            raise ValueError("No matching motion in the clip bank")
        else:
            body, root = _forward(self.weights, features(prompt, n, self.version))
        if not root_motion:
            root[:, [0,2]] = 0
        return dict(schema="motionforge.motion.v1", fps=fps, source=source, label=label,
                    canonical_joints=np.asarray(CANONICAL_JOINTS), root_translation_units="meters",
                    rotation_format="intrinsic XYZ radians, bind-relative",
                    rotations_xyz=np.clip(body, -np.pi, np.pi), root_translation=root.copy())

