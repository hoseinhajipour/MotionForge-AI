"""Steer a generated clip along a user-drawn ground path.

The canonical root joint is rotated to face the path tangent and the root
translation is projected onto the route, so walking and running follow the
drawn line while staying smooth.
"""
import numpy as np

ROOT_JOINT_INDEX = 1  # canonical hips; root translation is stored separately


def _catmull_rom(points, closed, samples=16):
    control = np.asarray(points, np.float32)
    if len(control) < 2:
        return control.copy()
    if closed:
        extended = np.vstack([control[-2], control[-1], control, control[0], control[1]])
        count = len(control)
    else:
        extended = np.vstack([control[0], control, control[-1]])
        count = len(control) - 1
    curve = []
    t = np.linspace(0.0, 1.0, samples, endpoint=False, dtype=np.float32)[:, None]
    for i in range(count):
        p0, p1, p2, p3 = extended[i], extended[i + 1], extended[i + 2], extended[i + 3]
        a = 2.0 * p1
        b = p2 - p0
        c = 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
        d = -p0 + 3.0 * p1 - 3.0 * p2 + p3
        curve.append(0.5 * (a + b * t + c * t * t + d * t * t * t))
    curve = np.vstack(curve)
    if closed:
        return np.vstack([curve, curve[0]])
    return np.vstack([curve, control[-1]])


def _arc_length(curve):
    step = np.hypot(np.diff(curve[:, 0]), np.diff(curve[:, 1]))
    return np.concatenate([[0.0], np.cumsum(step)]).astype(np.float32)


def _position_at(curve, cumulative, distance, closed):
    total = float(cumulative[-1])
    sample = np.mod(distance, total) if closed else np.clip(distance, 0.0, total)
    x = np.interp(sample, cumulative, curve[:, 0])
    z = np.interp(sample, cumulative, curve[:, 1])
    return np.stack([x, z], axis=1).astype(np.float32)


def _tangent_at(curve, cumulative, distance, closed):
    """Return a stable unit tangent from the arc-length parameterized curve."""
    total = float(cumulative[-1])
    epsilon = max(total / max(2 * len(curve), 2), 1e-4)
    before = _position_at(curve, cumulative, distance - epsilon, closed)
    after = _position_at(curve, cumulative, distance + epsilon, closed)
    tangent = after - before
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.divide(tangent, np.maximum(norm, 1e-8), out=np.zeros_like(tangent), where=norm > 1e-8)
    # Degenerate duplicate points inherit the nearest valid tangent.
    valid = np.flatnonzero(norm[:, 0] > 1e-8)
    if len(valid):
        for i in np.flatnonzero(norm[:, 0] <= 1e-8):
            tangent[i] = tangent[valid[np.argmin(np.abs(valid - i))]]
    return tangent


def _smooth_angles(values, window):
    values = np.unwrap(values.astype(np.float64))
    if window <= 1 or len(values) < 3:
        return values.astype(np.float32)
    kernel = np.ones(window, np.float64) / window
    half = window // 2
    padded = np.concatenate([np.repeat(values[:1], half), values, np.repeat(values[-1:], half)])
    return np.convolve(padded, kernel, mode="valid")[: len(values)].astype(np.float32)


def apply_motion_path(body, root, points, closed=False, fps=30.0, flip=False, smooth_seconds=0.3):
    """Project the root onto ``points`` and face the tangent. Mutates in place."""
    control = np.asarray(points, np.float32)
    if control.ndim != 2 or control.shape[0] < 2 or control.shape[1] != 2:
        return False
    if not np.isfinite(control).all() or not np.isfinite(root).all() or not np.isfinite(body).all():
        return False
    # Remove repeated controls; Catmull–Rom derivatives are undefined around
    # zero-length spans and those commonly occur in hand-drawn paths.
    keep = np.r_[True, np.linalg.norm(np.diff(control, axis=0), axis=1) > 1e-4]
    control = control[keep]
    if closed and len(control) > 1 and np.linalg.norm(control[0] - control[-1]) <= 1e-4:
        control = control[:-1]
    if len(control) < 2:
        return False
    curve = _catmull_rom(control, closed)
    cumulative = _arc_length(curve)
    length = float(cumulative[-1])
    frames = len(root)
    if length <= 1e-4 or frames < 2:
        return False

    # Preserve the source's *relative* speed rhythm when it exists, but avoid
    # freezing on a stationary or noisy root. A monotone blend prevents
    # backward travel and gives in-place generated actions a deterministic
    # constant-speed route.
    planar = np.hypot(np.diff(root[:, 0]), np.diff(root[:, 2]))
    profile = np.concatenate([[0.0], np.cumsum(planar)]).astype(np.float32)
    if float(profile[-1]) <= 1e-4 or not np.isfinite(profile).all():
        progress = np.linspace(0.0, 1.0, frames, dtype=np.float32)
    else:
        progress = profile / profile[-1]
        progress = np.maximum.accumulate(progress)
        if progress[-1] > 1e-6:
            progress /= progress[-1]
        # Blend toward uniform progress to suppress pauses and erratic dataset
        # root noise while retaining the broad cadence of authored motion.
        progress = .75 * progress + .25 * np.linspace(0, 1, frames, dtype=np.float32)
    distance = progress * length

    position = _position_at(curve, cumulative, distance, closed)
    tangent = _tangent_at(curve, cumulative, distance, closed)
    yaw = np.arctan2(tangent[:, 0], tangent[:, 1])
    yaw = _smooth_angles(yaw, max(1, int(round(smooth_seconds * fps))))
    if flip:
        yaw = yaw + np.pi

    # Cap turn rate so tight corners do not snap the pelvis. This keeps the
    # path heading continuous while allowing faster turns at higher frame rates.
    yaw = np.unwrap(yaw.astype(np.float64))
    max_step = np.deg2rad(360.0) / max(float(fps), 1.0)
    for i in range(1, frames):
        yaw[i] = yaw[i-1] + np.clip(yaw[i] - yaw[i-1], -max_step, max_step)

    root[:, 0] = position[:, 0]
    root[:, 2] = position[:, 1]
    body[:, ROOT_JOINT_INDEX, 1] = np.mod(yaw + np.pi, 2 * np.pi) - np.pi
    return True
