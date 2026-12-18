from pathlib import Path
from functools import lru_cache
from motionforge.gen2 import Gen2

import numpy as np

from motionforge.core import (_J, _TARGET, _sequence, _best_dataset, _phases, _resample, _tokens,
                              _text_features, dataset_signature)
from motionforge.runtime import predict_file as _predict
from rigging.canonical_skeleton import CANONICAL_JOINTS
from rigging.constraints import BOUNDS


def _read_clip(path, n=None):
    with np.load(path, allow_pickle=False) as motion:
        body = np.asarray(motion["body_rotations"], np.float32)
        root = np.asarray(motion["root_translation"], np.float32)
        units = str(motion["root_translation_units"].item()) if "root_translation_units" in motion else "legacy-centimeters"
    if body.ndim != 3 or body.shape[1] != _J or body.shape[2] < 3 or root.shape != (len(body), 3):
        raise ValueError(f"Invalid motion dimensions in {path}")
    if not np.isfinite(body).all() or not np.isfinite(root).all():
        raise ValueError(f"Non-finite motion values in {path}")
    if units == "legacy-centimeters":
        root *= 0.01
    elif units != "meters":
        raise ValueError(f"Unsupported root translation unit '{units}'.")
    if n is None:
        return body[:, :, :3], root
    return _resample(body[:, :, :3], n), _resample(root, n)


def _run_cycle(dataset, n, fps, net=None, loop=False):
    """Repeat a closed stride at source cadence, accumulating only planar travel."""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d
    pose, root = _read_clip(dataset["motion_path"])
    period = len(pose)-1
    rate = dataset.get("source_fps") or fps
    if period < 5 or not .35 <= period/rate <= 1.4:
        return None
    if np.max(np.abs(pose[-1]-pose[0])) > .15 or np.max(np.abs(np.diff(pose,axis=0))) > np.pi:
        return None
    if net:
        pose, root = net.guided(dataset["label"], len(pose), (pose,root))
    pose[:-1] = gaussian_filter1d(pose[:-1], .026*rate, axis=0, mode="wrap")
    phase = np.arange(n)*rate/fps
    if loop and n > 1 and phase[-1] >= .75*period:
        phase = np.linspace(0, round(phase[-1]/period)*period, n)
    travel = root[-1]-root[0]
    travel[1] = 0
    local = root-root[0]-np.linspace(0,1,len(root))[:,None]*travel
    def repeat(samples):
        samples[-1] = samples[0]
        return CubicSpline(np.arange(period+1), samples, bc_type="periodic")(phase)
    return repeat(pose).astype(np.float32), (repeat(local)+phase[:,None]/period*travel).astype(np.float32)


def _load_training_examples(datasets):
    if not datasets:
        raise ValueError("Add at least one FBX motion before training the local model.")
    inputs = np.empty((len(datasets), 64, 105), np.float32)
    targets = np.empty((len(datasets), 64, _TARGET), np.float32)
    inputs[:, :, 96:] = _phases(64)
    for i, item in enumerate(datasets):
        body, root = _read_clip(item["motion_path"], 64)
        caption = " ".join(part for part in (item["label"], item.get("description", "")) if part)
        inputs[i, :, :96] = _text_features(caption)
        targets[i, :, :-3] = body.reshape(64, -1)
        targets[i, :, -3:] = root
    return inputs.reshape(-1, 105), targets.reshape(-1, _TARGET)


def _normalized_limits(mean, scale):
    # Root translation is measured in metres and has no angular bounds.
    bounds = np.radians(np.asarray([BOUNDS[j] for j in CANONICAL_JOINTS], np.float32)).reshape(-1, 2)
    return (bounds - mean[:-3, None]) / scale[:-3, None]


def _pose_error(prediction, target, limits):
    # Gradient of squared error plus squared distance to the joint envelopes.
    error = prediction - target
    angles = prediction[:, :-3]
    error[:, :-3] += 0.5 * (angles - np.clip(angles, limits[:, 0], limits[:, 1]))
    return error


def train_local_model(datasets, output_path: Path, signature, progress_callback=None, epochs=160):
    inputs, targets = _load_training_examples(datasets)
    mean = targets.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = targets.std(axis=0)
    scale[scale < 1e-4] = 1
    limits = _normalized_limits(mean, scale)
    targets -= mean
    targets /= scale
    rng = np.random.default_rng(2026)
    w1 = (rng.standard_normal((105, 96)) * np.sqrt(2/105)).astype(np.float32)
    w2 = (rng.standard_normal((96, _TARGET)) * np.sqrt(2/96)).astype(np.float32)
    b1 = np.zeros(96, np.float32)
    b2 = np.zeros(_TARGET, np.float32)
    params = [w1, b1, w2, b2]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    epochs = max(1, epochs)
    for epoch in range(epochs):
        order = rng.permutation(len(inputs))
        for start in range(0, len(inputs), 128):
            batch = order[start:start+128]
            x = inputs[batch]
            hidden = np.tanh(x @ w1 + b1)
            dy = (2 / len(batch)) * _pose_error(hidden @ w2 + b2, targets[batch], limits)
            dh = (dy @ w2.T) * (1 - hidden**2)
            grads = [x.T @ dh, dh.sum(0), hidden.T @ dy, dy.sum(0)]
            step += 1
            for p, g, m, v in zip(params, grads, first, second):
                m *= 0.9
                m += 0.1*g
                v *= 0.999
                v += 0.001*g*g
                p -= 0.001 * (m / (1-0.9**step)) / (np.sqrt(v / (1-0.999**step)) + 1e-8)
        if progress_callback and (epoch % 5 == 0 or epoch == epochs-1):
            progress_callback((epoch+1)/epochs)
    if not all(np.isfinite(p).all() for p in [*params, mean, scale]):
        raise ValueError("Non-finite training result.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp")
    with temporary.open("wb") as target:
        np.savez_compressed(target, w1=w1, w2=w2, b1=b1, b2=b2, target_mean=mean,
                            target_scale=scale, signature=signature, format_version=2,
                            trained_clip_count=len(datasets))
    temporary.replace(output_path)


@lru_cache(maxsize=1)
def _gen2(path, stamp, signature):
    return Gen2(path, signature)


def generate_local_motion(prompt, datasets, duration, fps, hand_animation, root_motion,
                          model_path: Path | None = None, speed=1.0, exact_clip=False,
                          gen2_path=None, guided=False, seamless_loop=False, gen3_path=None, gen4_path=None,
                          seed=0, gen5_path=None, gen5_library_path=None):
    n = max(1, int(round(duration * fps)))
    net = _gen2(gen2_path,gen2_path.stat().st_mtime_ns,dataset_signature(datasets)) if gen2_path else None
    timeline = None
    cycle = None
    labels = {item["motion_path"]: item["label"] for item in datasets} if guided else {}
    def read(path, size):
        if net:
            return net.guided(labels[path], size, _read_clip(path))
        return _read_clip(path,size)
    if gen5_path or gen4_path:
        if gen5_path:
            from motionforge.gen5 import load,load_library
        else:
            from motionforge.gen4 import load
        path = gen5_path or gen4_path
        decoder = load(path,path.stat().st_mtime_ns)
        source_id = None
        library = None
        if gen5_path and gen5_library_path and gen5_library_path.is_file():
            try:
                library = load_library(gen5_library_path,gen5_library_path.stat().st_mtime_ns)
            except (OSError,ValueError,KeyError):
                # Keep the original Gen 5 vocabulary usable if an adapter file is damaged.
                library = None
        if library and library.select(prompt,seed) is not None:
            rotations,root,timeline = library.generate(prompt,duration,fps,seed,seamless_loop,speed)
            source_id = timeline.get("source_dataset_id")
        else:
            try:
                rotations,root,timeline = decoder.generate(prompt,duration,fps,seed,seamless_loop)
            except ValueError:
                if not library:
                    raise
                rotations,root,timeline = library.generate(prompt,duration,fps,seed,seamless_loop,speed)
                source_id = timeline.get("source_dataset_id")
        timeline["playback_speed"] = speed
        n = len(root)
    elif gen3_path:
        from .plan_gen3 import plan
        from .gen3 import refine
        rotations,root,timeline = plan(prompt,datasets,duration,fps,speed,seamless_loop)
        rotations,root = rotations.copy(),root.copy()
        contacts = refine(gen3_path,datasets,prompt,rotations,root,fps)
        n = len(root)
        source_id = timeline["clips"][0] if len(timeline["clips"])==1 else None
    elif net and not guided:
        rotations,root,timeline = net.compose(prompt,duration,fps,speed)
        n = len(root)
        source_id = None
    elif not exact_clip and (sequence := _sequence(prompt,datasets,duration,fps,speed,read)):
        rotations, root, timeline = sequence
        n = len(root)
        source_id = None
    elif model_path is not None:
        rotations, root = _predict(model_path, dataset_signature(datasets), prompt, n)
        source_id = None
    else:
        dataset, _ = _best_dataset(prompt, datasets)
        if dataset is None:
            if net:
                raise ValueError("No matching guide. Use Gen 2 text mode or choose another prompt.")
            return None
        words = _tokens(prompt) - {"person","someone","please","forward"}
        if not exact_clip and words == {"run"}:
            preferred = next((d for d in datasets if d["label"].lower()=="run forward"),dataset)
            if preferred["label"].lower() in ("run","running","run forward"):
                cycle = _run_cycle(preferred,n,fps,net,seamless_loop)
                if cycle is not None:
                    dataset = preferred
        rotations, root = cycle if cycle is not None else read(dataset["motion_path"], n)
        source_id = dataset["id"]
    if net and guided and n > 2 and cycle is None:
        from scipy.ndimage import gaussian_filter1d
        # A symmetric filter across action joins avoids delaying the motion.
        sigma = max(.5, fps * .045)
        angles = gaussian_filter1d(np.unwrap(rotations, axis=0), sigma, axis=0, mode="nearest")
        rotations = (angles + np.pi) % (2*np.pi) - np.pi
        root = gaussian_filter1d(root, sigma, axis=0, mode="nearest")
        if timeline and "starts" in timeline:
            # Ease into and out of each join, with a wider window at the seam.
            radius = max(2, round(.35 * fps))
            for start in timeline["starts"][1:]:
                window = slice(max(0, start-2*radius), min(n, start+2*radius))
                phase = (np.arange(n)[window] - start - .08*fps) / radius
                weight = np.cos(np.clip(np.abs(phase)-.45, 0, 1)*np.pi/2)**2
                for track, mix in ((angles, weight[:,None,None]), (root, weight[:,None])):
                    local = track[window]
                    local += mix * (gaussian_filter1d(local, .11*fps, axis=0, mode="nearest") - local)
            rotations = (angles + np.pi) % (2*np.pi) - np.pi
        if not (timeline and timeline.get("seated_tv")):
            root -= root[0].copy()
    body = np.zeros((n, _J, 6), np.float32)
    np.clip(rotations, -np.pi, np.pi, out=body[:, :, :3])
    if not hand_animation:
        for index, joint in enumerate(CANONICAL_JOINTS):
            if any(f in joint for f in ("thumb", "index", "middle", "ring", "pinky")):
                body[:, index] = 0
    if not root_motion:
        if gen3_path and timeline and "Watching TV" in timeline.get("actions",[]):
            # Sitting needs local hip travel even when scene locomotion is off.
            root[:,[0,2]] -= root[:1,[0,2]]
        else:
            root[:, [0, 2]] = 0
    result = {
        "body_rotations": body,
        "root_translation": root,
        "foot_contacts": np.zeros((n, 4), np.uint8),
        "body_mask": np.any(body != 0, axis=2).astype(np.uint8),
        "frame_mask": np.ones(n, np.uint8),
        "canonical_joints": np.asarray(CANONICAL_JOINTS, dtype="U32"),
        "face_channels": np.asarray([], dtype="U32"),
        "source_dataset_id": source_id,
        "running_cycle": cycle is not None,
    }
    if timeline:
        result["timeline"] = timeline
    if gen5_path or gen4_path:
        result["running_cycle"] = timeline["gait"]
        result["source_dataset_id"] = source_id
        return result,"gen5" if gen5_path else "gen4"
    if gen3_path:
        result["contact_probability"] = contacts
        result["running_cycle"] = timeline.get("gait",False)
        return result,"gen3"
    if net:
        return result, "gen2-guided" if guided else "gen2"
    if timeline:
        return result, "local-sequence"
    return result, "local-neural" if model_path is not None else "local-library"

