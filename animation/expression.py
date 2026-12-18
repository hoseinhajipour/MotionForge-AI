"""Lightweight, deterministic expression controls in bind-relative XYZ space."""
import re

import numpy as np

from rigging.canonical_skeleton import CANONICAL_JOINTS, FACE_CHANNELS

# Torso pitch, head pitch/yaw/roll, shoulder lift, elbow flex, nod amplitude,
# beat frequency. Positive pitch leans forward on the editor's Y-up Mixamo rig.
POSES = {
    "angry":           ( 10,  6,  0,  0,  6,  9, 2, 1.6),
    "extremely angry": ( 16, 10,  0,  0, 10, 16, 4, 2.0),
    "happy":           ( -6, -7,  0,  5,  4,  5, 3, 1.3),
    "laughing":        ( -8,-12,  0,  3,  6,  8, 7, 2.5),
    "evil laughter":   (-11,-14,  9, -6,  7, 13, 5, 1.9),
    "sad":             ( 12, 18,  0, -4, -7, -3, 2, 0.4),
    "crying":          ( 15, 23,  0,  4, -3, 12, 4, 2.3),
    "fear":            (-12,  8, 11, -4, 10, 22, 3, 3.2),
    "surprise":        (-10,-12,  0,  0,  9, 14, 2, 0.8),
    "confusion":       (  3,  2, 12, 17,  3,  6, 2, 0.7),
    "disgust":         ( -7,  6,-16,  8,  6,  8, 2, 1.1),
    "embarrassment":   (  6, 15, 18, -8,  5,  4, 2, 0.6),
    "suspicion":       (  5,  5,-19, -6,  2,  5, 1, 0.5),
    "excitement":      ( -5,-11,  0, -4,  9, 18, 5, 2.0),
    "pain":            ( 17,  9,  6, 12,  8, 16, 3, 1.5),
    "sleepiness":      (  8, 20,  0,  9, -5, -2, 7, 0.3),
}

PROMPT_EMOTIONS = (
    ("Extremely angry", ("extremely angry", "furious", "furiously", "enraged", "raging", "بسیار خشمگین")),
    ("Evil laughter", ("evil laughter", "evil laugh", "maniacal laugh")),
    ("Angry", ("angry", "angrily", "anger", "furious", "furiously", "enraged", "irate", "raging", "عصبانی", "خشمگین", "خشم")),
    ("Laughing", ("laughing", "laugh", "laughter", "خندان", "قهقهه")),
    ("Crying", ("crying", "cry", "weeping", "گریه", "گریان")),
    ("Excitement", ("excited", "exciting", "excitement", "thrilled", "هیجان زده", "هیجان‌زده")),
    ("Sleepiness", ("sleepy", "sleepiness", "drowsy", "tired", "خسته", "خواب آلود", "خواب‌آلود")),
    ("Embarrassment", ("embarrassed", "embarrassment", "shy", "خجالت زده", "خجالت‌زده")),
    ("Surprise", ("surprised", "surprise", "shocked", "amazed", "متعجب", "شگفت زده", "شگفت‌زده")),
    ("Confusion", ("confused", "confusion", "puzzled", "گیج", "سردرگم")),
    ("Disgust", ("disgusted", "disgust", "grossed out", "چندش", "منزجر")),
    ("Suspicion", ("suspicious", "suspicion", "skeptical", "بدگمان", "مشکوک")),
    ("Fear", ("fearful", "fear", "scared", "afraid", "ترسیده", "وحشت زده", "وحشت‌زده")),
    ("Pain", ("painful", "pain", "hurt", "درد", "دردمند")),
    ("Sad", ("sad", "sadness", "unhappy", "grief", "غمگین", "ناراحت")),
    ("Happy", ("happy", "happiness", "joyful", "joy", "smiling", "خوشحال", "شاد")),
)


def resolve_prompt_emotion(prompt, emotion="Neutral"):
    """Use a prompt's first explicit mood when the emotion control is neutral/automatic."""
    requested = str(emotion).strip()
    if requested.casefold() not in {"", "neutral", "auto", "automatic"}:
        return requested

    text = str(prompt).casefold()
    for label, terms in PROMPT_EMOTIONS:
        for term in terms:
            term = term.casefold()
            if any("\u0600" <= char <= "\u06ff" for char in term):
                matched = term in text
            else:
                match = re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text)
                if match:
                    before = text[max(0, match.start() - 18):match.start()]
                    matched = not re.search(r"\b(?:not|never|without|don't|do not|isn't)\s+(?:very\s+)?$", before)
                else:
                    matched = False
            if matched:
                return label
    return "Neutral"


def express_hands(motion, emotion, intensity):
    """Close the fingers into fists for angry poses when hand animation is enabled."""
    if emotion.strip().casefold() not in {"angry", "extremely angry"} or intensity <= 0:
        return
    body = motion["body_rotations"]
    amount = np.deg2rad(34.0) * float(intensity)
    for side in ("left", "right"):
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            for joint in (1, 2, 3):
                body[:, INDEX[f"{side}_{finger}_{joint}"], 0] = np.maximum(
                    body[:, INDEX[f"{side}_{finger}_{joint}"], 0], amount
                )
    motion["body_mask"] = np.any(body != 0, axis=2).astype(np.uint8)


# Deviation gain, secondary sway in degrees, facial gain.
STYLES = {
    "realistic": (0., 0., 1.), "stylized": (.16, 2., 1.1),
    "cartoon": (.34, 4., 1.24), "highly exaggerated": (.53, 6., 1.38),
    "slapstick": (.72, 9., 1.5),
}
INDEX = {name:i for i,name in enumerate(CANONICAL_JOINTS)}


def express_body(motion, emotion, intensity, style, fps, timeline=None, loop=False):
    """Apply once after selecting the source. Keep root, fingers and legs intact."""
    pose = POSES.get(emotion.strip().lower())
    gain, sway, _ = STYLES.get(style.lower(), STYLES["realistic"])
    if not gain and not (pose and intensity):
        return
    body = motion["body_rotations"][:, :, :3]
    n = len(body)
    t = np.arange(n, dtype=np.float32)
    if timeline and "seated" in timeline:
        # Keep the entire seated hold still and reduce offsets near the mouth.
        t -= np.clip(t-timeline["seated"], 0, timeline["drink"]-timeline["seated"])
    t /= fps
    phase = 2*np.pi*t
    weight = np.ones(n, np.float32)
    if timeline and "drink" in timeline:
        weight -= .85*np.clip((t-timeline["seated"]/fps)/.45,0,1)
    if loop and n>1:
        phase = np.linspace(0, 2*np.pi, n, dtype=np.float32)

    def wave(freq):
        return np.sin(phase * (max(1,round(freq*t[-1])) if loop else freq))

    def add(name, axis, degrees):
        body[:,INDEX[name],axis] += np.deg2rad(degrees)*weight

    if gain:
        # Amplify movement around its own centre without scaling the bind offset.
        for joint in ("chest","upper_chest","neck","head","left_upper_arm","right_upper_arm",
                      "left_forearm","right_forearm"):
            angles = body[:,INDEX[joint]]
            centre = np.arctan2(np.sin(angles).mean(0),np.cos(angles).mean(0))
            delta = (angles-centre+np.pi)%(2*np.pi)-np.pi
            angles += weight[:,None]*np.clip(gain*delta,-.28,.28)
        beat = wave(1.45 if style.lower()=="slapstick" else .85)
        add("spine",2,sway*beat)
        add("chest",0,-sway*(.6+.45*wave(1.7)))
        add("head",2,-sway*.8*beat)

    if pose and intensity:
        lean, pitch, yaw, roll, lift, flex, nod, frequency = pose
        pulse = wave(frequency)
        amount = intensity*(1+.35*gain)
        for name, fraction in (("spine",.4),("chest",.4),("upper_chest",.2)):
            add(name,0,amount*fraction*(lean+.45*nod*pulse))
        add("neck",0,amount*pitch*.3)
        add("head",0,amount*(pitch*.7+nod*pulse))
        add("head",1,amount*yaw)
        add("head",2,amount*(roll+.35*nod*wave(frequency*.5)))
        for side, sign in (("left",1),("right",-1)):
            # Mixamo clavicles share the elevation axis, elbows bend in opposite directions.
            add(side+"_clavicle",0,-amount*(lift+.3*nod*pulse))
            add(side+"_forearm",2,sign*amount*flex)
    np.clip(body,-np.pi,np.pi,out=body)
    if loop:
        body[-1]=body[0]
    motion["body_mask"] = np.any(body!=0,axis=2).astype(np.uint8)


# Entries without a side apply to both matching channels.
FACE = {
    "angry": dict(browDown=.84, eyeSquint=.48, mouthClose=.52, jawOpen=.08),
    "extremely angry": dict(browDown=.95, eyeSquint=.72, mouthClose=.65, jawOpen=.35),
    "happy": dict(mouthSmile=.8, cheekSquint=.38, jawOpen=.12),
    "laughing": dict(mouthSmile=.9, cheekSquint=.6, jawOpen=.7),
    "evil laughter": dict(mouthSmile=.85, browDown=.6, jawOpen=.6),
    "sad": dict(mouthFrown=.65, browInnerUp=.72, jawOpen=.08),
    "crying": dict(mouthFrown=.85, browInnerUp=.9, eyeSquint=.6, jawOpen=.4),
    "fear": dict(eyeWide=.78, browInnerUp=.82, mouthFrown=.4, jawOpen=.35),
    "surprise": dict(eyeWide=.8, browOuterUp=.8, jawOpen=.65),
    "confusion": dict(browOuterUpLeft=.8, browDownRight=.45, mouthLeft=.32, jawOpen=.15),
    "disgust": dict(noseSneer=.85, mouthUpperUp=.6, eyeSquint=.4, jawOpen=.22),
    "embarrassment": dict(mouthSmile=.28, browInnerUp=.52, eyeSquint=.3, jawOpen=.06),
    "suspicion": dict(eyeSquint=.65, browDownLeft=.6, browOuterUpRight=.5, jawOpen=.04),
    "excitement": dict(mouthSmile=.92, eyeWide=.63, jawOpen=.5),
    "pain": dict(eyeSquint=.92, browDown=.7, mouthFrown=.75, jawOpen=.42),
    "sleepiness": dict(eyeBlink=.68, jawOpen=.25),
}


def facial_expression(face, phase, text, emotion, intensity, style):
    emotion = resolve_prompt_emotion(text, emotion).strip().lower()
    envelope = np.minimum(1, np.minimum(phase, 1-phase)*6)
    weight = intensity*STYLES.get(style.lower(),STYLES["realistic"])[2]
    blink = (np.abs(np.sin(2*np.pi*phase*1.2))<.08).astype(np.float32)
    for i,name in enumerate(FACE_CHANNELS):
        base = name.removesuffix("Left").removesuffix("Right")
        values = FACE.get(emotion,{})
        face[:,i] = values.get(name,values.get(base,0))*envelope*weight
        if base=="eyeBlink":
            face[:,i]=np.maximum(face[:,i],blink*.85)
        if name=="jawOpen" and emotion in {"laughing","evil laughter","crying"}:
            face[:,i]*=.5+.5*np.abs(np.sin(6*np.pi*phase))
        if name=="jawOpen" and "shout" in text:
            face[:,i]=np.maximum(face[:,i],.8*weight*envelope)
    np.clip(face,0,1,out=face)

