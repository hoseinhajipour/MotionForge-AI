"""Blend independently generated prompt clips into one continuous take.

Each segment knows its start frame and its own body/root/facial arrays. Root
translation is re-anchored so consecutive windows flow into each other instead
of snapping back to the origin, and the body rotations and facial weights are
cross-faded along the shortest angular path at every boundary so the joins stay
smooth. Gaps hold the previous pose.
"""
import numpy as np


def resample(values, frames):
    source = np.asarray(values, np.float32)
    if len(source) == frames or len(source) < 1 or frames < 1:
        return source.copy()
    positions = np.linspace(0.0, len(source) - 1, frames)
    lower = positions.astype(np.intp)
    upper = np.minimum(lower + 1, len(source) - 1)
    weight = (positions - lower).astype(np.float32).reshape((-1,) + (1,) * (source.ndim - 1))
    return source[lower] * (1.0 - weight) + source[upper] * weight


def _shortest_delta(target, base):
    return (target - base + np.pi) % (2 * np.pi) - np.pi


def _smoothstep(value):
    return value * value * (3.0 - 2.0 * value)


def compose_timeline(segments, total_frames, fps, blend_seconds=0.35):
    """Segments are dicts with ``start`` and ``body``/``root``/``face`` arrays."""
    if not segments or total_frames < 1:
        raise ValueError("At least one timeline segment is required.")
    shape = segments[0]["body"].shape[1:]
    face_count = segments[0]["face"].shape[1]
    body = np.zeros((total_frames, *shape), np.float32)
    root = np.zeros((total_frames, 3), np.float32)
    face = np.zeros((total_frames, face_count), np.float32)
    filled = np.zeros(total_frames, bool)

    starts = []
    windows = {}
    previous_end = None
    for segment in sorted(segments, key=lambda item: item["start"]):
        start = max(0, int(segment["start"]))
        local_body, local_face = segment["body"], segment["face"]
        local_root = np.array(segment["root"], np.float32, copy=True)
        # Anchor each window to where the previous one ended so the root keeps a
        # single continuous trajectory instead of teleporting back to the origin.
        if previous_end is not None and len(local_root):
            local_root += previous_end - local_root[0]
        for i in range(len(local_body)):
            frame = start + i
            if frame >= total_frames:
                break
            body[frame] = local_body[i]
            root[frame] = local_root[i]
            face[frame] = local_face[i]
            filled[frame] = True
        if len(local_root):
            last = min(len(local_root), total_frames - start) - 1
            previous_end = local_root[last]
        starts.append(start)
        windows[start] = max(windows.get(start, 0), len(local_body))

    if not filled.any():
        raise ValueError("Segments fall outside the timeline range.")
    if not filled.all():
        known = np.where(filled)[0]
        for frame in range(total_frames):
            if filled[frame]:
                continue
            previous = known[known <= frame]
            source = previous[-1] if len(previous) else known[0]
            body[frame] = body[source]
            root[frame] = root[source]
            face[frame] = face[source]
            filled[frame] = True

    ramp = max(1, int(round(blend_seconds * fps)))
    for start in sorted(set(starts)):
        if start <= 0 or start >= total_frames:
            continue
        base_body = body[start - 1].copy()
        base_face = face[start - 1].copy()
        limit = min(ramp, windows[start])
        for step in range(limit):
            frame = start + step
            if frame >= total_frames:
                break
            weight = _smoothstep(min(1.0, (step + 1) / ramp))
            body[frame, :, :3] = base_body[:, :3] + weight * _shortest_delta(body[frame, :, :3], base_body[:, :3])
            body[frame, :, 3:] = (1.0 - weight) * base_body[:, 3:] + weight * body[frame, :, 3:]
            face[frame] = (1.0 - weight) * base_face + weight * face[frame]
    return body, root, face
