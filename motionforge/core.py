import hashlib
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .skeleton import CANONICAL_JOINTS

_J = len(CANONICAL_JOINTS)
_TARGET = _J * 3 + 3
_ACTIONS = set("attack aim block bow catch clap clench crawl dance dodge fall gesture grab jump kick kneel punch reach run sit stand stomp step throw turn walk wave fire shoot reload salute slide climb swim sneak roll push pull open close hit die".split())
_STOP = set("a an and are be been being can could do does doing character clip animation animations movement motion please make create generate perform someone person for from in is of the to with while then after before into onto as at by you your it they he she search cues source rig metadata profile coverage mapped joints full body شخصیت کاراکتر حرکت با به در و لطفا لطفاً".split())
_FORMS = {
    "walk": "walking walks walked", "run": "running runn runs ran",
    "jump": "jumping jumps jumped", "dance": "dancing danc dances danced",
    "kick": "kicking kicks kicked", "punch": "punching punches punched",
    "wave": "waving waves waved", "clap": "clapping claps clapped",
    "stomp": "stomping stomps stomped", "clench": "clenches clenching clenched",
}
_LEGACY = {word: base for base, forms in _FORMS.items() for word in forms.split()}
_EXTRA = {
    "backward": "backwards عقب", "forward": "forwards جلو", "left": "چپ", "right": "راست",
    "fast": "quickly سریع تند", "slow": "slowly آرام آهسته",
    "run": "بدو دویدن میدود بدود", "jump": "پرش بپر میپرد بپرد",
    "turn": "turns بچرخ چرخش میچرخد بچرخد", "dance": "رقص برقص میرقصد",
    "sit": "sitting sits بنشین", "stand": "stands", "wave": "waving",
}
_EXTRA.update({
    "walk": "قدم پیادهروی", "drink": "drinks بنوش مینوشد نوشیدن",
    "clap": "تشویق", "wave": "waving", "stretch": "کشش",
    "swim": "swimming swims شنا", "crawl": "خزیدن بخز", "kneel": "زانو kneels",
    "crouch": "crouched crouches چمباتمه", "fall": "falls افتادن میافتد",
    "throw": "throws پرتاب", "carry": "carries حمل", "pick": "picks بردار",
    "reach": "reaches", "kick": "لگد", "punch": "مشت", "idle": "ساکن",
    "sit": "sitting sits بنشین مینشیند نشستن", "stand": "stands ایستاده بایست میایستد",
    "box": "جعبه", "object": "شیء وسیله", "stairs": "پله", "chair": "صندلی",
    "nod": "nodding nods", "push": "pushes هل", "pull": "pulls",
    "bend": "bends خم", "jog": "jogging jogs", "spin": "spinning spins",
    "shake": "shaking shakes", "hand": "hands", "smile": "smiles smiling",
    "roll": "rolls غلت", "look": "looks نگاه", "bow": "bows تعظیم",
})
_ACTIONS.update("drink stretch swim crouch carry pick nod push pull bend jog spin roll look shake".split())
_EXTRA.update({
    "open": "opens opening opened بازکن بگشا", "close": "closes closing closed ببند",
    "enter": "enters entering entered", "exit": "exits exiting exited",
    "hold": "holds holding held", "place": "places placing placed",
    "put": "puts putting", "lift": "lifts lifting lifted",
    "drop": "drops dropping dropped", "press": "presses pressing pressed",
    "answer": "answers answering answered",
    "door": "doors درب", "cabinet": "cabinets", "refrigerator": "fridge refrigerators",
    "button": "buttons", "switch": "switches", "phone": "phones", "bottle": "bottles",
    "aim": "aims aiming target targeting نشانه نشانهگیری",
    "shoot": "shoots shooting fire firing شلیک",
    "reload": "reloading reloads rearm بارگذاری",
    "fire": "firing fires shoot shooting شلیک",
    "salute": "saluting salutes سلام نظامی احترام",
    "dodge": "dodges dodging evade evasion جاخالی گریختن",
    "climb": "climbs climbing بالا رفتن",
    "slide": "slides sliding سر خوردن",
    "sneak": "sneaks sneaking stealth پنهانی",
    "lie": "lying lies lay درازکش دراز کشیدن",
    "kneel": "kneeling kneels زانو زدن",
    "die": "dies dying death dead defeated defeat مردن مرگ",
    "hit": "hits hitting impact struck strike ضربه برخورد",
    "fight": "fighting fights combat combatant مبارزه",
    "block": "blocking blocks defend defense guard دفاع",
    "attack": "attacking attacks assault combat حمله",
    "sprint": "sprinting sprinting running fast quickly دویدن سریع",
    "stroll": "strolling walking walk آرام قدمزدن",
    "evade": "evading evasion dodge dodging فرار جاخالی",
    "laugh": "laughing laughs laughter خندیدن خنده",
    "cry": "crying cries tears گریه",
    "angry": "anger angrily furious enraged خشم عصبانی خشمگین",
    "happy": "happiness joyful joy cheerful شادی خوشحال",
    "sad": "sadness unhappy sorrowful غم ناراحت غمگین",
    "surprised": "surprise shocked astonished متعجب شگفتزده",
})
_ACTIONS.update("open close enter exit hold place put lift drop press answer aim reload fire shoot salute dodge climb slide sneak lie die hit fight sprint stroll evade laugh cry angry happy sad surprised".split())
_ALIASES = {**_LEGACY, **{w: k for k, words in _EXTRA.items() for w in words.split()}}
_OPPOSITE = dict(left="right", right="left", forward="backward", backward="forward",
                 fast="slow", slow="fast")
# Minimum score a segment must reach before the library will claim a clip for it.
_MIN_MATCH = .25
# Every separator that can join two actions. Commas and "and" are included so a
# prompt like "opens the door, takes a drink and drinks it" is read as three
# actions instead of one unrelated match.
_SEPARATORS = r"\s*(?:[,;]|\band then\b|\bthen\b|\bfollowed by\b|\band\b|سپس|بعدش|بعد از آن)\s*"


def _split_actions(text):
    parts = (part.strip(" ,،.;") for part in re.split(_SEPARATORS, text.lower()))
    return [part for part in parts if part]



@lru_cache(maxsize=8192)
def _tokens(text, legacy=False):
    if not legacy:
        text = text.replace("ي", "ی").replace("ك", "ک").replace("\u200c", "").replace("،", " ")
        text = re.sub(r"\bمی\s+", "می", text)
        text = re.sub(r"بلند (?:شو|میشود)", " sit to stand ", text)
        text = re.sub(r"قدم (?:بزن|میزند)", " walk ", text)
        text = re.sub(r"راه\s+(?:رفتن|میرود|برو|برود)", " walk ", text)
        text = re.sub(r"دست\s+تکان\s+(?:میدهد|بدهد|بده)", " wave ", text)
        text = re.sub(r"دست\s+(?:میزند|بزند|بزن)", " clap ", text)
    aliases = _LEGACY if legacy else _ALIASES
    result = set()
    for word in re.findall(r"[a-z0-9\u0600-\u06ff]+", text.lower()):
        if word not in _STOP:
            word = aliases.get(word, word)
            result.add(word[:-3] if word.endswith("ing") and len(word) > 5 else word)
    return frozenset(result)


def _best_dataset(prompt, datasets):
    exact = prompt.strip().casefold()
    if not exact:
        return None, 0.0
    for item in datasets:
        if item["label"].strip().casefold() == exact:
            return item, 1.0
    direction = _transition(prompt)
    words = _tokens(prompt)
    actions = words & _ACTIONS
    if actions == {"sit"} or direction == "sit":
        preferred = "standing to sitting transition"
    elif direction == "stand" and ("sit" in words or "up" in words):
        preferred = "sitting to standing"
    elif actions == {"stand"}:
        preferred = "standing idle"
    else:
        preferred = None
    basic = {"clap":"clap while standing", "crouch":"crouch idle", "jump":"jump up",
             "dance":"hip hop dancing with arms", "reach":"reaching out gesture",
             "shake":"2 people shaking hands part 1", "turn":"left turn in place"}
    if len(actions) == 1:
        action = next(iter(actions))
        if action in basic and words <= {action, "person", "please", "someone", "now",
                                         "left" if action == "turn" else "hand"}:
            if (action != "turn" or "left" in words) and (action != "shake" or "hand" in words):
                preferred = basic[action]
    if preferred and (len(actions) == 1 or actions <= {"stand", "sit"}):
        for item in datasets:
            if item["label"].lower() == preferred:
                return item, 0.95
    conflicts = {_OPPOSITE[t] for t in words if t in _OPPOSITE} - words
    # Rare words ("door", "refrigerator") are far more informative than common
    # ones ("walk", "idle"), so weight every shared token by inverse document
    # frequency before measuring cosine similarity.
    labels = [_tokens(item["label"]) for item in datasets]
    search_texts = [
        _tokens(" ".join(part for part in (
            item.get("label", ""), item.get("description", ""), item.get("source_name", "")
        ) if part))
        for item in datasets
    ]
    frequencies = Counter()
    for label in search_texts:
        frequencies.update(label)
    total = max(1, len(search_texts))
    weight = {token: max(np.float32(.05), np.log(1 + total / (1 + frequencies.get(token, 0))))
              for token in words}
    norm_words = float(np.sqrt(sum(value * value for value in weight.values()))) or 1.0
    best, high = None, 0.0
    for item, label, search_terms in zip(datasets, labels, search_texts):
        if ("sit" in actions and "stand" not in actions and "stand" in label
                and _transition(item["label"]) == "stand"):
            continue
        if direction and {"stand", "sit"} <= label and _transition(item["label"]) != direction:
            continue
        shared = words & search_terms
        if not shared or not conflicts.isdisjoint(search_terms):
            continue
        overlap = sum(weight[token] for token in shared)
        norm_label = float(np.sqrt(sum(max(np.float32(.05),
                                           np.log(1 + total / (1 + frequencies.get(token, 0)))) ** 2
                                       for token in search_terms))) or 1.0
        score = overlap / (norm_words * norm_label)
        if actions:
            score = 0.65 * len(actions & search_terms) / len(actions | (search_terms & _ACTIONS)) + 0.35 * score
        if score > high:
            best, high = item, score
            if score == 1:
                break
    return best, high


def dataset_signature(datasets):
    ordered = sorted((
        str(d["id"]), str(d["created_at"]), str(d["label"]),
        str(d.get("description", "")), str(d.get("source_name", "")),
    ) for d in datasets)
    return hashlib.sha256(repr(ordered).encode("utf-8")).hexdigest()


def _text_features(text, legacy=False):
    features = np.zeros(96, np.float32)
    tokens = _tokens(text, legacy)
    for token in tokens:
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        features[int.from_bytes(digest[:4], "little") % 96] += 1 if digest[4] & 1 else -1
    return features / np.float32(max(1, len(tokens)) ** 0.5)


def _phases(n):
    phase = np.linspace(0, 1, n)
    columns = [phase]
    for i in range(1, 5):
        angle = 2 * np.pi * i * phase
        columns.extend((np.sin(angle), np.cos(angle)))
    return np.column_stack(columns).astype(np.float32)


def _resample(values, sample_count):
    source = np.asarray(values, np.float32)
    if not source.ndim or not len(source):
        raise ValueError("Motion clip contains no frames.")
    if len(source) == sample_count:
        return source.copy()
    positions = np.linspace(0, len(source)-1, sample_count)
    lower = positions.astype(np.intp)
    upper = np.minimum(lower+1, len(source)-1)
    weight = (positions-lower).astype(np.float32).reshape((-1,) + (1,)*(source.ndim-1))
    return source[lower]*(1-weight) + source[upper]*weight


def _transition(text):
    verbs = re.findall(r"\b(?:stand(?:s|ing)?|sit(?:s|ting)?)\b", text.lower())
    if len(verbs) >= 2:
        return "sit" if verbs[0].startswith("stand") else "stand"
    if verbs:
        return "sit" if verbs[0].startswith("sit") else "stand"
    return None


_FACING_JOINT = CANONICAL_JOINTS.index("hips")


def _facing_delta(target, base):
    return (target - base + np.pi) % (2 * np.pi) - np.pi


def _reorient(pose, offset, delta):
    """Turn a whole clip around the up axis so it faces the previous heading."""
    angle = np.float32(delta)
    pose = np.array(pose, np.float32, copy=True)
    # Imported clips carry their global heading on the hips, so twisting its
    # yaw points every child bone the same way.
    axis = (slice(None), _FACING_JOINT, 1)
    pose[axis] = (pose[axis] + angle + np.pi) % (2 * np.pi) - np.pi
    offset = np.array(offset, np.float32, copy=True)
    cosine, sine = np.cos(angle), np.sin(angle)
    x, z = offset[:, 0].copy(), offset[:, 2].copy()
    offset[:, 0] = x * cosine + z * sine
    offset[:, 2] = -x * sine + z * cosine
    return pose, offset


def _chain(text, datasets, duration, fps, speed, read_clip):
    parts = _split_actions(text)
    if len(parts) == 1:
        return None
    if len(parts) > 8:
        raise ValueError("Use up to eight actions in one sequence.")
    if re.search(r"\d+\s*(?:seconds?|secs?|ثانیه)", text):
        raise ValueError("Explicit pauses are currently supported for sitting and drinking.")
    clips = []
    retrieval = None
    for index, part in enumerate(parts):
        # "Take a drink" means retrieval when drinking is explicitly deferred.
        if (re.search(r"\btake(?:s)? (?:a|the) drink\b", part)
                and "refrigerator" in _tokens(text)
                and any(re.search(r"\b(?:consume|sip|drink)\b.*\bdrink\b", later)
                        for later in parts[index+1:])
                and any(d["label"].lower() == "reaching out gesture" for d in datasets)):
            part = "reaching out gesture"
            retrieval = index
        clip, score = _best_dataset(part, datasets)
        if not clip or score < _MIN_MATCH:
            raise ValueError(f"No reliable clip for: {part.strip()}")
        clips.append(clip)
    frames = max(round(duration*fps/speed), len(clips)*max(2, round(.8*fps)))
    edges = np.linspace(0, frames, len(clips)+1, dtype=int)
    kitchen = retrieval == 2 and len(clips) == 5 and [
        c["label"].lower() for c in clips
    ] == ["standing idle", "opening cabinet door", "reaching out gesture",
          "closing cabinet door", "drinking"]
    if kitchen:
        edges = np.rint(frames * np.array([0, .09, .29, .48, .65, 1])).astype(int)
    body = np.empty((frames,_J,3), np.float32)
    root = np.empty((frames,3), np.float32)
    for action_index, (clip, start, stop) in enumerate(zip(clips, edges, edges[1:])):
        pose, offset = read_clip(clip["motion_path"], stop-start)
        if action_index == retrieval and len(pose) >= 8:
            # The library gesture ends overhead. Keep the shelf-height reach.
            span = slice(round(.25*len(pose)), round(.68*len(pose)))
            pose = _resample(np.unwrap(pose[span], axis=0), stop-start)
            offset = _resample(offset[span], stop-start)
        if start:
            # Independent clips rarely share a heading. Turn the incoming clip so
            # it continues the previous one's facing instead of blending a ~180°
            # spin through the hips.
            heading = _facing_delta(body[start-1, _FACING_JOINT, 1], pose[0, _FACING_JOINT, 1])
            pose, offset = _reorient(pose, offset, heading)
        body[start:stop] = pose
        root[start:stop] = offset-offset[0] + (root[start-1] if start else 0)
        if start:
            k = min((stop-start)//3, max(1, round(.2*fps)))
            t = np.linspace(0,1,k+1,dtype=np.float32)[1:,None,None]
            weight = t*t*(3-2*t)
            delta = (pose[:k]-body[start-1]+np.pi) % (2*np.pi)-np.pi
            body[start:start+k] = (body[start-1]+weight*delta+np.pi) % (2*np.pi)-np.pi
    return body, root, dict(actions=[c["label"] for c in clips], starts=edges[:-1].tolist(),
                            clips=[c["id"] for c in clips], **({"interaction": "fridge"} if kitchen else {}))


def _timed_tv(text, datasets, fps, read_clip):
    """Keep explicit holds independent of playback speed and transition time."""
    seconds = r"\s+for\s+(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b"
    pattern = (
        r"(?:(?:the |a )?(?:person|character|they|he|she) )?stand(?:s|ing)?" + seconds
        + r"[,; ]+(?:then )?(?:they )?sit(?:s)?(?: down)?(?: on (?:the |a )?(?:sofa|couch|chair))?"
        + r" (?:and|while) watch(?:es|ing)? (?:the )?(?:television|tv)" + seconds
        + r"[,; ]+(?:after which |then )?(?:they )?stand(?:s)? up(?: again)?"
        + r"(?: and (?:remain|stay)s? standing)?" + seconds + r"[.!]?"
    )
    match = re.fullmatch(pattern, " ".join(text.split()))
    if not match:
        return None
    holds = [float(value) for value in match.groups()]
    if min(holds) <= 0 or sum(holds) > 60:
        raise ValueError("Standing and watching times must be positive and total at most 60 seconds.")
    before, watching, after = [max(1, round(t*fps)) for t in holds]
    down = next((d for d in datasets if d["label"].lower()=="standing to sitting transition"), None)
    if down is None:
        raise ValueError("This sequence requires a standing to sitting transition.")
    def duration(clip):
        return min(4., max(1., (clip.get("frame_count") or 60)/(clip.get("source_fps") or 30)))
    # Prefer the matching chair transition over longer floor-to-standing takes.
    up = min((d for d in datasets if d["label"].lower()=="sitting to standing"),
             key=lambda d: abs(duration(d)-duration(down)), default=None)
    nd = max(2, round(duration(down)*fps))
    nu = max(2, round(duration(up or down)*fps))
    if before+nd+watching+nu+after > 60*fps:
        raise ValueError("Reduce the holds to fit both transitions within 60 seconds.")
    sit, offset = read_clip(down["motion_path"], nd)
    if offset[-1,1] > offset[0,1]:
        sit, offset = sit[::-1], offset[::-1]
    offset = offset-offset[0]
    rise, travel = read_clip(up["motion_path"], nu) if up else (sit[::-1], offset[::-1])
    if travel[-1,1] < travel[0,1]:
        rise, travel = rise[::-1], travel[::-1]
    travel = travel-travel[0]+offset[-1]
    seated = before+nd
    get_up = seated+watching
    end = get_up+nu
    phase = np.linspace(0,1,watching,dtype=np.float32)
    blend = phase*phase*(3-2*phase)
    delta = (rise[0]-sit[-1]+np.pi)%(2*np.pi)-np.pi
    rest = sit[-1]+blend[:,None,None]*delta
    body = np.concatenate((np.repeat(sit[:1],before,axis=0), sit, rest, rise,
                           np.repeat(rise[-1:],after,axis=0)))
    root = np.concatenate((np.zeros((before,3),np.float32),offset,
                           np.repeat(offset[-1:],watching,axis=0),travel,
                           np.repeat(travel[-1:],after,axis=0)))
    for start, count in ((0,before),(seated,watching),(end,after)):
        t = np.arange(count)/fps
        fade = np.minimum(1,np.minimum(t,t[::-1])*3)
        body[start:start+count,CANONICAL_JOINTS.index("chest"),0] += .014*fade*np.sin(1.6*t)
        if start == seated:
            body[start:start+count,CANONICAL_JOINTS.index("head"),1] += .025*fade*np.sin(1.7*t)
    return body, root, dict(actions=["Standing","Sitting down","Watching TV","Standing up","Standing"],
                            starts=[0,before,seated,get_up,end],
                            clips=[down["id"],down["id"],down["id"],(up or down)["id"],(up or down)["id"]])



def _sequence(prompt, datasets, duration, fps, speed, read_clip):
    """Compose a seated upper-body gesture over a completed sit transition."""
    text = prompt.lower()
    timed = _timed_tv(text, datasets, fps, read_clip)
    if timed is not None:
        return timed
    # A seated activity describes one sustained pose, not a second action.
    if re.fullmatch(
        r"[^,;]*?\b(?:sitting|seated|sits)\b(?: on (?:a |the )?(?:sofa|couch|chair))?"
        r"\s+(?:(?:and|while)\s+)?(?:is\s+)?watch(?:es|ing)?\s+(?:the\s+)?(?:tv|television)[.!?\s]*",
        " ".join(text.split())
    ) and not re.search(r"\bthen\b", text):
        options = {d["label"].lower(): d for d in datasets}
        idle = next((options[k] for k in ("sitting in chair hands resting on thighs",
                     "sitting still in a chair", "sitting with breathing idle")
                     if k in options), None)
        down = options.get("standing to sitting transition")
        if idle or down:
            n = max(1, round(duration*fps/speed))
            if idle:
                body, root = read_clip(idle["motion_path"], n)
                root = root - root[0]
                root[:,1] -= .43
            else:
                poses, offsets = read_clip(down["motion_path"], max(2, 2*fps))
                body = np.repeat(poses[-1:], n, axis=0)
                root = np.zeros((n,3), np.float32)
                root[:,1] = min(-.35, offsets[-1,1]-offsets[0,1])
            t = np.arange(n)/fps
            head = CANONICAL_JOINTS.index("head")
            body[:,head,1] = .025*np.sin(1.7*t)
            body[:,head,0] += .012*np.sin(2.1*t)
            return body, root, dict(actions=["Watching TV while seated"], starts=[0],
                                    clips=[(idle or down)["id"]], seated_tv=True)
    sit = re.search(r"\bsit(?:s|ting)?\b|بنشین|می[‌ ]?نشیند", text)
    drink = re.search(r"\b(?:drink(?:s|ing)?|sip(?:s|ping)?)\b|بنوش|می[‌ ]?نوشد", text)
    if not sit or not drink or drink.start() < sit.end() or _transition(text) == "stand":
        return _chain(text, datasets, duration, fps, speed, read_clip)
    gap = text[sit.end():drink.start()]
    delay = re.search(r"(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s\b|ثانیه)", gap)
    wait = float(delay[1]) if delay else 0.5
    if wait > 54:
        raise ValueError("The seated pause must be at most 54 seconds.")
    clips = {d["label"].strip().lower(): d for d in datasets}
    down = clips.get("standing to sitting transition") or clips.get("sitting down arms outside armrests")
    gesture = clips.get("drinking") or clips.get("drink")
    if not down or not gesture:
        raise ValueError("Import a Standing To Sitting Transition and a Drinking clip first.")

    # Budget in playback frames. Explicit pauses are independent of motion speed.
    pause = round(wait * fps)
    n = max(round(duration * fps / speed), pause + round(5.5 * fps))
    available = n - pause
    start = round(available * 0.12)
    seated = round(available * 0.42)
    sip = seated + pause
    pose, offset = read_clip(down["motion_path"], seated - start + 1)
    if offset[-1, 1] > offset[0, 1]:
        pose, offset = pose[::-1], offset[::-1]
    indices = np.clip(np.arange(n) - start, 0, len(pose)-1)
    body = pose[indices]
    root = offset[indices] - offset[0]
    upper, _ = read_clip(gesture["motion_path"], n - sip)
    joints = [i for i, name in enumerate(CANONICAL_JOINTS)
              if name not in ("root", "hips") and not name.endswith(("_leg", "_foot", "_toe"))]
    # Ease into the gesture along the shortest angular path, retaining seated hips and legs.
    t = np.minimum(np.arange(n - sip) / max(1, round(0.45 * fps)), 1)
    weight = (t*t*(3-2*t))[:, None, None]
    base = body[seated, joints]
    delta = (upper[:, joints] - base + np.pi) % (2*np.pi) - np.pi
    body[sip:, joints] = (base + weight * delta + np.pi) % (2*np.pi) - np.pi
    timeline = dict(stand=0, sit=start, seated=seated, drink=sip, pause_seconds=pause/fps,
                    clips=[down["id"], gesture["id"]])
    return body, root, timeline


