import numpy as np

from animation.expression import express_body, express_hands, facial_expression, resolve_prompt_emotion

from rigging.canonical_skeleton import CANONICAL_JOINTS, FACE_CHANNELS


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def generate_procedural_motion(
    prompt: str,
    duration: float,
    fps: int,
    emotion: str,
    emotion_intensity: float,
    style: str,
    body_animation: bool,
    facial_animation: bool,
    hand_animation: bool,
    root_motion: bool,
    seamless_loop: bool,
    seed: int,
) -> dict:
    emotion = resolve_prompt_emotion(prompt, emotion)
    rng = np.random.default_rng(seed)
    t = max(1, int(round(duration * fps)))
    phase = np.linspace(0.0, 1.0, t, dtype=np.float32)
    body = np.zeros((t, len(CANONICAL_JOINTS), 6), dtype=np.float32)
    root = np.zeros((t, 3), dtype=np.float32)
    face = np.zeros((t, len(FACE_CHANNELS)), dtype=np.float32)
    joints = {name: i for i, name in enumerate(CANONICAL_JOINTS)}

    text = prompt.lower()
    intensity = float(emotion_intensity)
    style_exaggeration = {"realistic": 0.35, "stylized": 0.65, "cartoon": 1.0, "highly exaggerated": 1.35, "slapstick": 1.5}.get(style.lower(), 1.0)

    if body_animation:
        sway = np.sin(2 * np.pi * (phase * 2.0 - 0.25))
        idle = 0.05 * style_exaggeration

        if "walk" in text or "run" in text:
            speed = 1.8 if "run" in text else 0.9
            step = np.sin(2 * np.pi * speed * phase)
            opposite = np.cos(2 * np.pi * speed * phase)
            body[:, joints["left_upper_leg"], 0] = 0.22 * step * style_exaggeration
            body[:, joints["right_upper_leg"], 0] = -0.22 * step * style_exaggeration
            body[:, joints["left_lower_leg"], 0] = np.maximum(-0.15 * opposite, 0.0)
            body[:, joints["right_lower_leg"], 0] = np.maximum(0.15 * opposite, 0.0)
            body[:, joints["spine"], 2] = 0.03 * sway
            if root_motion:
                root[:, 2] = np.clip(np.linspace(0.0, 1.2 if "run" not in text else 2.0, t), 0.0, None)

        elif "sit" in text:
            bend = _smoothstep((phase - 0.15) / 0.45)
            for name in ("left_upper_leg", "right_upper_leg"):
                body[:, joints[name], 0] = 0.8 * bend
            for name in ("left_lower_leg", "right_lower_leg"):
                body[:, joints[name], 0] = -1.25 * bend

        elif "point" in text:
            raise_progress = _smoothstep((phase - 0.15) / 0.35)
            body[:, joints["right_shoulder"], 1] = -0.7 * raise_progress
            body[:, joints["right_upper_arm"], 1] = -1.45 * raise_progress
            body[:, joints["right_forearm"], 0] = -0.15 * raise_progress

        else:
            body[:, joints["spine"], 2] = idle * sway
            body[:, joints["head"], 2] = idle * -sway

        raise_both = "raise" in text or "celebrate" in text or "shout" in text
        if raise_both:
            raise_progress = np.clip((phase - 0.12) / 0.38, 0.0, 1.0)
            raise_progress = _smoothstep(raise_progress)
            for side in ("left", "right"):
                body[:, joints[f"{side}_shoulder"], 1] = (-1.35 if side == "left" else 1.35) * raise_progress
                body[:, joints[f"{side}_upper_arm"], 0] = 0.85 * raise_progress

        if "clench" in text or "fist" in text:
            if hand_animation:
                for side in ("left", "right"):
                    for finger in ("thumb", "index", "middle", "ring", "pinky"):
                        for part in (1, 2, 3):
                            j = joints[f"{side}_{finger}_{part}"]
                            body[:, j, 0] = 0.55 * intensity

        if "stomp" in text:
            stomps = 2 if "twice" in text or "both" in text else 1
            foot_cycle = np.abs(np.sin(np.pi * stomps * phase))
            strike = np.sin(np.pi * stomps * phase) < 0
            body[:, joints["left_lower_leg"], 0] = 0.45 * foot_cycle * style_exaggeration
            body[:, joints["right_lower_leg"], 0] = 0.45 * (1.0 - foot_cycle) * style_exaggeration
            body[:, joints["hips"], 1] -= 0.08 * strike.astype(np.float32)
            root[:, 1] = -0.08 * strike.astype(np.float32)

        data = {"body_rotations":body}
        express_body(data, emotion, intensity, style, fps, loop=seamless_loop)
        if hand_animation:
            express_hands(data, emotion, intensity)

    if facial_animation:
        facial_expression(face, phase, text, emotion, intensity, style)

    if seamless_loop:
        body[-1] = body[0]
        root[-1] = root[0]
        face[-1] = face[0]

    body_mask = np.where(np.any(body != 0.0, axis=2), 1.0, 0.0).astype(np.uint8)
    face_mask = np.where(face != 0.0, 1.0, 0.0).astype(np.uint8)
    foot_contacts = np.zeros((t, 4), dtype=np.uint8)
    foot_contacts[:, 0] = 1
    foot_contacts[:, 2] = 1

    return {
        "body_rotations": body,
        "root_translation": root,
        "facial_weights": face,
        "foot_contacts": foot_contacts,
        "body_mask": body_mask,
        "face_mask": face_mask,
        "frame_mask": np.ones(t, dtype=np.uint8),
        "canonical_joints": np.asarray(CANONICAL_JOINTS, dtype="U32"),
        "face_channels": np.asarray(FACE_CHANNELS, dtype="U32"),
    }
