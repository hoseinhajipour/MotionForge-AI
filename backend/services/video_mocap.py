"""Markerless motion capture from video for the MotionForge motion library.

A pose model (MediaPipe Pose Landmarker) is run over every decoded frame on the
GPU delegate when available (Direct3D 12 on the local RTX GPU) and on the CPU
otherwise. The detected landmarks are retargeted to the canonical 55 joint
skeleton and stored as an ``.npz`` clip in exactly the format the FBX importer
produces, so captured clips join the motion library and train the neural models
without any special casing.

Only the retargeting maths is needed by tests and by the server for validation,
so MediaPipe and OpenCV are imported lazily inside :func:`extract_motion`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rigging.canonical_skeleton import CANONICAL_JOINTS

# MediaPipe Pose Landmarker landmark indices (33 point model).
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

LANDMARK_COUNT = 33

# Rest (T-pose) direction of every animated canonical bone, expressed in the
# character frame (X = character right, Y = up, Z = forward).
REST_DIRECTIONS = {
    "hips": (1.0, 0.0, 0.0),
    "spine": (0.0, 1.0, 0.0),
    "neck": (0.0, 1.0, 0.0),
    "left_clavicle": (1.0, 0.0, 0.0),
    "left_upper_arm": (1.0, 0.0, 0.0),
    "left_forearm": (1.0, 0.0, 0.0),
    "left_hand": (1.0, 0.0, 0.0),
    "right_clavicle": (-1.0, 0.0, 0.0),
    "right_upper_arm": (-1.0, 0.0, 0.0),
    "right_forearm": (-1.0, 0.0, 0.0),
    "right_hand": (-1.0, 0.0, 0.0),
    "left_upper_leg": (0.0, -1.0, 0.0),
    "left_lower_leg": (0.0, -1.0, 0.0),
    "left_foot": (0.0, 0.0, 1.0),
    "right_upper_leg": (0.0, -1.0, 0.0),
    "right_lower_leg": (0.0, -1.0, 0.0),
    "right_foot": (0.0, 0.0, 1.0),
}

# Bones that only inherit their parent's orientation (no landmark of their own).
INHERITED = {"chest", "upper_chest", "head", "left_shoulder", "right_shoulder"}

FIXED_JOINT = {"root"}

BONE_PARENT = {
    "hips": "root",
    "spine": "hips",
    "chest": "spine",
    "upper_chest": "chest",
    "neck": "upper_chest",
    "head": "neck",
    "left_clavicle": "upper_chest",
    "left_shoulder": "left_clavicle",
    "left_upper_arm": "left_shoulder",
    "left_forearm": "left_upper_arm",
    "left_hand": "left_forearm",
    "right_clavicle": "upper_chest",
    "right_shoulder": "right_clavicle",
    "right_upper_arm": "right_shoulder",
    "right_forearm": "right_upper_arm",
    "right_hand": "right_forearm",
    "left_upper_leg": "hips",
    "left_lower_leg": "left_upper_leg",
    "left_foot": "left_lower_leg",
    "left_toe": "left_foot",
    "right_upper_leg": "hips",
    "right_lower_leg": "right_upper_leg",
    "right_foot": "right_lower_leg",
    "right_toe": "right_foot",
}
for _side in ("left", "right"):
    for _finger in ("thumb", "index", "middle", "ring", "pinky"):
        for _part in (1, 2, 3):
            _joint = f"{_side}_{_finger}_{_part}"
            BONE_PARENT[_joint] = (
                f"{_side}_{_finger}_{_part - 1}" if _part > 1 else f"{_side}_hand"
            )

_ROOT_INDEX = CANONICAL_JOINTS.index("root")
_HIPS_INDEX = CANONICAL_JOINTS.index("hips")


def _unit(vectors: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    safe = lengths > 1e-8
    result = np.where(safe, vectors / np.where(safe, lengths, 1.0), fallback)
    return result


def _rotation_between(source: np.ndarray, target: np.ndarray) -> Rotation:
    """Shortest (swing) rotation taking ``source`` unit vectors onto ``target``."""
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    if source.ndim < target.ndim:
        source = np.broadcast_to(source, target.shape).copy()
    cross = np.cross(source, target)
    dot = np.clip(np.einsum("...i,...i->...", source, target), -1.0, 1.0)
    sine = np.linalg.norm(cross, axis=-1)
    angle = np.arctan2(sine, dot)
    axis = np.zeros_like(cross)
    normal = sine > 1e-8
    axis[normal] = cross[normal] / sine[normal][..., None]
    opposite = (~normal) & (dot < 0)
    if np.any(opposite):
        # Deterministic perpendicular axis for antiparallel pairs (180 turns).
        candidate_a = np.cross(source[opposite], np.array([0.0, 0.0, 1.0]))
        candidate_b = np.cross(source[opposite], np.array([0.0, 1.0, 0.0]))
        use_a = np.linalg.norm(candidate_a, axis=-1) > 1e-6
        perpendicular = np.where(use_a[..., None], candidate_a, candidate_b)
        axis[opposite] = _unit(perpendicular, np.array([1.0, 0.0, 0.0]))
    return Rotation.from_rotvec(axis * angle[..., None])


def _identity(count: int) -> Rotation:
    return Rotation.from_quat(np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (count, 1)))


def to_character_frame(landmarks: np.ndarray) -> np.ndarray:
    """MediaPipe world landmarks (x right, y down, z into the scene) -> Y up.

    The vertical axis is flipped so the pose is upright in the character frame
    (X = character right, Y = up, Z = forward).
    """
    points = np.asarray(landmarks, np.float64).copy()
    points[..., 1] *= -1.0
    return points


def _observed_directions(points: np.ndarray) -> dict[str, np.ndarray]:
    hip_center = 0.5 * (points[:, LEFT_HIP] + points[:, RIGHT_HIP])
    shoulder_center = 0.5 * (points[:, LEFT_SHOULDER] + points[:, RIGHT_SHOULDER])
    head_center = 0.5 * (points[:, LEFT_EAR] + points[:, RIGHT_EAR])
    directions = {
        "hips": points[:, RIGHT_HIP] - points[:, LEFT_HIP],
        "spine": shoulder_center - hip_center,
        "neck": head_center - shoulder_center,
        "left_clavicle": points[:, LEFT_SHOULDER] - shoulder_center,
        "left_upper_arm": points[:, LEFT_ELBOW] - points[:, LEFT_SHOULDER],
        "left_forearm": points[:, LEFT_WRIST] - points[:, LEFT_ELBOW],
        "left_hand": points[:, LEFT_INDEX] - points[:, LEFT_WRIST],
        "right_clavicle": points[:, RIGHT_SHOULDER] - shoulder_center,
        "right_upper_arm": points[:, RIGHT_ELBOW] - points[:, RIGHT_SHOULDER],
        "right_forearm": points[:, RIGHT_WRIST] - points[:, RIGHT_ELBOW],
        "right_hand": points[:, RIGHT_INDEX] - points[:, RIGHT_WRIST],
        "left_upper_leg": points[:, LEFT_KNEE] - points[:, LEFT_HIP],
        "left_lower_leg": points[:, LEFT_ANKLE] - points[:, LEFT_KNEE],
        "left_foot": points[:, LEFT_FOOT_INDEX] - points[:, LEFT_ANKLE],
        "right_upper_leg": points[:, RIGHT_KNEE] - points[:, RIGHT_HIP],
        "right_lower_leg": points[:, RIGHT_ANKLE] - points[:, RIGHT_KNEE],
        "right_foot": points[:, RIGHT_FOOT_INDEX] - points[:, RIGHT_ANKLE],
    }
    return directions


def retarget_landmarks(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retarget character-frame landmarks to canonical Euler rotations.

    ``points`` has shape ``(frames, 33, 3)`` in metres, Y up. Returns
    ``body`` ``(frames, 55, 3)`` local Euler XYZ radians and ``root``
    ``(frames, 3)`` metric root translation (in place, with a vertical bob).
    """
    points = np.asarray(points, np.float64)
    if points.ndim != 3 or points.shape[1] != LANDMARK_COUNT or points.shape[2] != 3:
        raise ValueError("Expected landmark positions with shape (frames, 33, 3).")
    frames = points.shape[0]
    if frames < 2:
        raise ValueError("A motion clip needs at least two frames.")

    observed = _observed_directions(points)
    up = np.array([0.0, 1.0, 0.0])

    world: dict[str, Rotation] = {}
    local: dict[str, Rotation] = {}
    identity = _identity(frames)
    root_world = identity
    body = np.zeros((frames, len(CANONICAL_JOINTS), 3), np.float32)

    for index, joint in enumerate(CANONICAL_JOINTS):
        parent = BONE_PARENT.get(joint)
        parent_world = world[parent] if parent else root_world
        if joint in FIXED_JOINT:
            world[joint] = identity
            local[joint] = identity
        elif joint in REST_DIRECTIONS:
            rest = np.array(REST_DIRECTIONS[joint], np.float64)
            target = _unit(observed[joint], rest)
            world[joint] = _rotation_between(rest, target)
            local[joint] = parent_world.inv() * world[joint]
        else:
            # Inherited bones (torso segments, shoulders, fingers, toes).
            world[joint] = parent_world
            local[joint] = identity
        body[:, index] = local[joint].as_euler("XYZ").astype(np.float32)

    # Face the camera-relative clip along +Z using the pelvis/torso orientation.
    pelvis_right = _unit(observed["hips"], np.array([1.0, 0.0, 0.0]))
    torso_up = _unit(observed["spine"], up)
    facing = _unit(np.cross(torso_up, pelvis_right), np.array([0.0, 0.0, 1.0]))
    yaw = np.arctan2(facing[:, 0], facing[:, 2])
    clip_yaw = math.atan2(float(np.mean(np.sin(yaw))), float(np.mean(np.cos(yaw))))
    body[:, _ROOT_INDEX, 1] = np.float32(-clip_yaw)

    # Root translation: in place horizontally, with the vertical bob taken from
    # the ankles (the world landmarks are hip centred, so no global drift exists).
    hip_center = 0.5 * (points[:, LEFT_HIP] + points[:, RIGHT_HIP])
    ankle_height = 0.5 * (points[:, LEFT_ANKLE, 1] + points[:, RIGHT_ANKLE, 1])
    bob = ankle_height[0] - ankle_height
    root = np.zeros((frames, 3), np.float32)
    root[:, 1] = np.clip(bob, -0.4, 0.4).astype(np.float32)
    return body, root


def _fill_missing(sequence: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolate frames with no detection, holding at the edges."""
    filled = np.array(sequence, np.float64)
    index = np.arange(len(sequence))
    for column in range(sequence.shape[1]):
        good = valid[:, column]
        if good.all():
            continue
        if not good.any():
            filled[:, column] = 0.0
            continue
        for axis in range(sequence.shape[2]):
            filled[:, column, axis] = np.interp(
                index, index[good], sequence[good, column, axis]
            )
    return filled


def _smooth(sequence: np.ndarray, window: int) -> np.ndarray:
    """Smooth a signal along time, unwrapping nothing (works on positions)."""
    values = np.asarray(sequence, np.float64)
    count = values.shape[0]
    span = int(window)
    if count < 3 or span < 3:
        return values.astype(np.float32)
    span = min(span, count if count % 2 else count - 1)
    if span < 3:
        return values.astype(np.float32)
    try:
        from scipy.signal import savgol_filter

        return savgol_filter(values, span, min(2, span - 1), axis=0).astype(np.float32)
    except Exception:  # pragma: no cover - scipy is a hard dependency.
        kernel = np.ones(span, np.float64) / span
        pad = span // 2
        padded = np.concatenate(
            [np.repeat(values[:1], pad, 0), values, np.repeat(values[-1:], pad, 0)], 0
        )
        cumulative = np.cumsum(padded, 0)
        cumulative = np.concatenate([np.zeros_like(cumulative[:1]), cumulative], 0)
        averaged = (cumulative[span:] - cumulative[:-span]) / span
        return averaged[:count].astype(np.float32)


def smooth_window(fps: float) -> int:
    span = int(round(max(3.0, fps * 0.12)))
    return span if span % 2 else span + 1


def build_clip(landmarks: np.ndarray, confidence: np.ndarray, fps: float):
    """Turn raw detections into a canonical clip ready to be saved."""
    points = to_character_frame(landmarks)
    valid = confidence > 0.35
    filled = _fill_missing(points, valid)
    filled = _smooth(filled, smooth_window(fps))
    body, root = retarget_landmarks(filled)
    body[..., :3] = np.clip(body[..., :3], -np.pi, np.pi)
    root = _smooth(root, smooth_window(fps))
    root[:, 1] -= root[0, 1]
    return body, root


def save_clip(path: Path, body: np.ndarray, root: np.ndarray) -> None:
    padded = np.zeros((body.shape[0], len(CANONICAL_JOINTS), 6), np.float32)
    padded[..., :3] = body
    np.savez_compressed(
        path,
        body_rotations=padded,
        root_translation=root.astype(np.float32),
        root_translation_units=np.asarray("meters"),
    )


def _create_landmarker(model_path: Path, prefer_gpu: bool):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    def options(delegate):
        return vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(model_path), delegate=delegate
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )

    if prefer_gpu:
        try:
            return vision.PoseLandmarker.create_from_options(
                options(mp_python.BaseOptions.Delegate.GPU)
            ), "GPU"
        except Exception:
            pass
    return (
        vision.PoseLandmarker.create_from_options(
            options(mp_python.BaseOptions.Delegate.CPU)
        ),
        "CPU",
    )


def decode_frames(video_path: Path, target_fps: float, max_width: int, progress=None):
    """Decode a video to RGB frames at ``target_fps`` (fast OpenCV/FFmpeg path)."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("The uploaded video could not be opened.")
    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if source_fps <= 0:
            source_fps = target_fps
        stride = max(1, int(round(source_fps / max(target_fps, 1.0))))
        frames = []
        read = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if read % stride == 0:
                height, width = frame.shape[:2]
                if width > max_width:
                    scale = max_width / width
                    frame = cv2.resize(
                        frame,
                        (max_width, max(1, int(round(height * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            read += 1
            if progress and total and read % 60 == 0:
                progress(min(0.35, 0.35 * read / total), "Decoding video frames")
        if not frames:
            raise RuntimeError("The video contains no readable frames.")
        return frames
    finally:
        capture.release()


def extract_motion(
    video_path: Path,
    output_path: Path,
    target_fps: float = 30.0,
    max_width: int = 720,
    model_path: Path | None = None,
    prefer_gpu: bool = True,
    progress=None,
    max_frames: int = 12000,
) -> dict:
    """Capture motion from ``video_path`` and write a canonical clip npz."""
    import mediapipe as mp

    if model_path is None:
        from backend.core.config import POSE_LANDMARKER_MODEL

        model_path = POSE_LANDMARKER_MODEL
    model_path = Path(model_path)
    if not model_path.is_file():
        raise RuntimeError(
            "The pose model is missing. Expected a pose_landmarker .task file under storage/models."
        )

    def report(fraction: float, message: str) -> None:
        if progress:
            progress(float(fraction), message)

    report(0.0, "Loading pose model")
    landmarker, device = _create_landmarker(model_path, prefer_gpu)
    try:
        frames = decode_frames(video_path, target_fps, max_width, progress=report)
        if len(frames) > max_frames:
            frames = frames[:max_frames]
        step = 1000.0 / max(target_fps, 1.0)
        landmarks = np.zeros((len(frames), LANDMARK_COUNT, 3), np.float32)
        confidence = np.zeros((len(frames), LANDMARK_COUNT), np.float32)
        detected = 0
        stamp = 0
        for index, frame in enumerate(frames):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
            stamp = max(stamp + 1, int(round(index * step)))
            result = landmarker.detect_for_video(image, stamp)
            if result.pose_world_landmarks:
                pose = result.pose_world_landmarks[0]
                points = np.array([[p.x, p.y, p.z] for p in pose], np.float32)
                weights = np.array(
                    [getattr(p, "visibility", 1.0) for p in pose], np.float32
                )
                landmarks[index] = points
                confidence[index] = weights
                detected += 1
            if index % 20 == 0:
                report(0.35 + 0.55 * index / len(frames), f"Tracking pose frame {index}/{len(frames)}")
        if detected < max(2, len(frames) // 20):
            raise ValueError(
                "No usable human pose was detected. Use a video where the full body stays visible."
            )
        report(0.92, "Retargeting to the MotionForge skeleton")
        body, root = build_clip(landmarks, confidence, target_fps)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_clip(output_path, body, root)
        report(1.0, "Motion captured")
        return {
            "frame_count": int(body.shape[0]),
            "fps": float(target_fps),
            "duration": float(body.shape[0] / max(target_fps, 1.0)),
            "device": device,
            "detected_frames": int(detected),
            "mean_visibility": float(confidence.mean()),
        }
    finally:
        landmarker.close()
