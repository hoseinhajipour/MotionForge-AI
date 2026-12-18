"""Deterministic, source-grounded names and search descriptions for motion clips."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath


_CORRECTIONS = {
    "turining": "Turning",
    "cpr": "CPR",
    "tv": "TV",
    "npc": "NPC",
    "ai": "AI",
    "fbx": "FBX",
    "vr": "VR",
}
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with"}
_SOURCE_NOISE = {
    "animation", "animations", "anim", "clip", "fbx", "mixamo", "take", "v", "ver", "version",
    "idle", "walk", "walking", "run", "running", "forward", "backward", "backwards", "left", "right", "w", "with", "the",
}
_SOURCE_WORDS = {
    "esquiva": "Dodge",
    "rasteira": "Leg Sweep",
    "meialua": "Crescent Kick",
    "meia": "Crescent",
    "lua": "Moon",
    "oldman": "Old Man",
    "zombie": "Zombie",
    "catwalk": "Catwalk",
    "unarmed": "Unarmed",
    "torch": "Torch",
    "rifle": "Rifle",
    "pistol": "Pistol",
    "sword": "Sword",
    "boxing": "Boxing",
    "capoeira": "Capoeira",
    "frank": "Frank",
    "platformer": "Platformer",
    "old": "Old",
    "man": "Man",
    "w": "With",
}
_ORDINALS = {
    "first": "1", "one": "1", "second": "2", "two": "2", "third": "3", "three": "3",
    "fourth": "4", "four": "4", "fifth": "5", "five": "5", "sixth": "6", "six": "6",
    "seventh": "7", "seven": "7", "eighth": "8", "eight": "8", "ninth": "9", "nine": "9",
}

# These are deliberately lexical families: they improve retrieval without
# claiming that a clip contains an action that its title or source does not name.
_SEARCH_FAMILIES = (
    (("walk", "walks", "walking", "walked", "gait", "stroll", "stride", "step"),
     ("walk", "walking", "stroll", "stride", "take steps", "راه رفتن", "قدم زدن")),
    (("run", "runs", "running", "ran", "jog", "jogs", "jogging", "sprint", "sprinting"),
     ("run", "running", "jog", "sprint", "move quickly", "دویدن")),
    (("jump", "jumps", "jumping", "leap", "leaps", "leaping", "hopping"),
     ("jump", "jumping", "leap", "hop", "پرش", "پریدن")),
    (("turn", "turns", "turning", "rotate", "rotating", "pivot"),
     ("turn", "turning", "rotate", "pivot", "چرخیدن", "بچرخ")),
    (("idle", "waiting", "wait", "resting", "rest"),
     ("idle", "wait", "stand still", "rest in place", "ایستادن", "منتظر ماندن")),
    (("stand", "stands", "standing", "stood"), ("stand", "standing up", "stand upright", "ایستادن", "بایست")),
    (("sit", "sits", "sitting", "seated"),
     ("sit", "sitting down", "seated", "نشستن", "بنشین")),
    (("kneel", "kneels", "kneeling"),
     ("kneel", "kneeling", "زانو زدن")),
    (("crouch", "crouches", "crouching", "squat", "squatting"),
     ("crouch", "crouching", "squat", "خم شدن", "چمباتمه")),
    (("crawl", "crawls", "crawling"),
     ("crawl", "crawling", "خزیدن")),
    (("climb", "climbs", "climbing"),
     ("climb", "climbing", "بالا رفتن")),
    (("swim", "swims", "swimming"),
     ("swim", "swimming", "شنا")),
    (("dance", "dances", "dancing", "danced", "breakdance", "breakdancing", "bellydance", "bboy"),
     ("dance", "dancing", "رقص", "رقصیدن")),
    (("wave", "waves", "waving"), ("wave", "waving", "دست تکان دادن")),
    (("clap", "claps", "clapping"), ("clap", "clapping", "applaud", "تشویق", "دست زدن")),
    (("punch", "punches", "punching", "jab", "uppercut", "strike"),
     ("punch", "punching", "jab", "uppercut", "strike", "مشت", "مشت زدن")),
    (("kick", "kicks", "kicking", "roundhouse", "crescent"),
     ("kick", "kicking", "roundhouse kick", "لگد", "لگد زدن")),
    (("block", "blocks", "blocking", "guard", "guarding", "defend", "defending"),
     ("block", "blocking", "guard", "defend", "دفاع", "دفاع کردن")),
    (("fall", "falls", "falling", "fell", "drop", "dropping", "stumble", "stumbling"),
     ("fall", "falling", "drop", "stumble", "سقوط", "افتادن")),
    (("dodge", "dodges", "dodging", "evade", "evasion", "escape"),
     ("dodge", "dodging", "evade", "escape", "جا خالی دادن", "گریز")),
    (("throw", "throws", "throwing", "toss", "tossing"), ("throw", "throwing", "toss", "پرتاب")),
    (("grab", "grabs", "grabbing", "grasp", "grasping", "pick", "picking"),
     ("grab", "grabbing", "pick up", "برداشتن", "گرفتن")),
    (("reach", "reaches", "reaching", "extend", "extending", "stretch", "stretching"),
     ("reach", "reaching out", "extend an arm", "stretch forward", "دست دراز کردن")),
    (("hold", "holds", "holding", "held", "grip", "gripping"),
     ("hold", "holding", "grip", "carry an item", "گرفتن و نگه داشتن")),
    (("carry", "carries", "carrying", "carried"), ("carry", "carrying", "transport an item", "حمل کردن")),
    (("lift", "lifts", "lifting", "raised", "raising"), ("lift", "lifting", "raise", "بلند کردن")),
    (("drink", "drinks", "drinking", "sip", "sipping"), ("drink", "drinking", "sip", "نوشیدن")),
    (("eat", "eats", "eating", "bite", "biting", "chew", "chewing"),
     ("eat", "eating", "bite", "chew", "غذا خوردن", "گاز گرفتن")),
    (("talk", "talks", "talking", "speak", "speaking", "conversation"),
     ("talk", "talking", "speak", "speaking", "گفتگو", "صحبت کردن")),
    (("shake", "shakes", "shaking", "handshake"), ("shake hands", "handshake", "دست دادن")),
    (("point", "points", "pointing"), ("point", "pointing", "اشاره کردن")),
    (("cartwheel", "cartwheeling", "backflip", "flip", "somersault", "handstand"),
     ("cartwheel", "backflip", "somersault", "flip", "acrobatics", "پشتک", "وارو")),
    (("box", "boxing", "jab", "hook", "uppercut", "cross", "sparring"),
     ("boxing", "punch", "jab", "hook", "uppercut", "cross", "sparring", "بوکس")),
    (("baseball", "batting", "batter", "pitch", "pitching", "catcher"),
     ("baseball", "batter", "batting", "pitch", "catch", "بیسبال")),
    (("soccer", "football", "goalkeeper", "goalie"), ("soccer", "football", "goalkeeper", "فوتبال")),
    (("cpr", "resuscitation", "reviving"), ("CPR", "resuscitation", "first aid", "احیای قلبی")),
    (("workout", "exercise", "squat", "curl", "crunch", "fitness"),
     ("workout", "exercise", "fitness", "strength training", "تمرین ورزشی")),
    (("agree", "agrees", "agreeing", "acknowledge", "acknowledging", "agreement"),
     ("agree", "nod yes", "acknowledge", "affirm", "تأیید", "سر تکان دادن")),
    (("disagree", "disagrees", "disagreement", "shake head", "no gesture"),
     ("disagree", "shake head no", "refuse", "رد کردن", "نه گفتن")),
    (("smile", "smiles", "smiling"), ("smile", "smiling", "لبخند")),
    (("laugh", "laughs", "laughing", "laughter"), ("laugh", "laughing", "خندیدن")),
    (("cry", "cries", "crying", "sobbing", "sob"), ("cry", "crying", "sob", "گریه کردن")),
    (("push", "pushes", "pushing"), ("push", "pushing", "هل دادن")),
    (("pull", "pulls", "pulling"), ("pull", "pulling", "کشیدن")),
    (("open", "opens", "opening"), ("open", "opening", "باز کردن")),
    (("close", "closes", "closing"), ("close", "closing", "بستن")),
    (("aim", "aims", "aiming", "target", "targeting"), ("aim", "aiming", "point", "target", "نشانه گرفتن")),
    (("shoot", "shoots", "shooting", "fire", "firing"), ("shoot", "shooting", "fire", "firing", "شلیک")),
    (("hit", "hits", "hitting", "impact", "struck", "strike", "reaction"),
     ("hit", "impact", "get hit", "hit reaction", "ضربه", "واکنش به ضربه")),
    (("die", "dies", "dying", "death", "dead", "defeat"),
     ("die", "dying", "death", "defeated", "مردن", "مرگ")),
    (("lie", "lies", "lying", "lay", "reclining", "recline"),
     ("lie down", "lying down", "recline", "دراز کشیدن")),
    (("look", "looks", "looking", "glance", "glancing", "scan", "scanning"),
     ("look", "look around", "glance", "scan surroundings", "نگاه کردن", "اطراف را نگاه کردن")),
    (("bow", "bows", "bowing"), ("bow", "bowing", "تعظیم")),
    (("salute", "salutes", "saluting"), ("salute", "saluting", "سلام نظامی")),
)

_CUE_GROUPS = (
    ("backward", "backwards", "reverse", "in reverse", "عقب"),
    ("forward", "ahead", "forwards", "جلو"),
    ("left", "leftward", "چپ"),
    ("right", "rightward", "راست"),
    ("rifle", "gun", "weapon", "تفنگ", "سلاح"),
    ("pistol", "handgun", "sidearm", "تپانچه"),
    ("sword", "blade", "شمشیر"),
    ("phone", "cellphone", "mobile phone", "تلفن"),
    ("door", "درب"),
    ("chair", "seat", "صندلی"),
    ("table", "میز"),
    ("bottle", "بطری"),
    ("fast", "quick", "quickly", "rapid", "سریع", "تند"),
    ("slow", "slowly", "gentle", "آرام", "آهسته"),
    ("angry", "anger", "furious", "enraged", "خشمگین", "عصبانی"),
    ("happy", "happiness", "joy", "joyful", "شاد", "خوشحال"),
    ("sad", "sadness", "unhappy", "غمگین", "ناراحت"),
    ("bored", "boredom", "restless", "بی حوصله"),
)

_SEARCH_STOP = _SMALL_WORDS | {
    "a", "about", "action", "again", "also", "animation", "animations", "around", "at", "character",
    "clip", "cues", "do", "does", "doing", "file", "for", "generate", "make", "me", "motion", "movement",
    "of", "perform", "please", "prompt", "sequence", "show", "showing", "someone", "source", "the", "this",
    "to", "use", "with", "you", "your", "person", "model", "now", "can", "could", "would", "should", "is",
    "are", "was", "were", "be", "been", "being", "it", "its", "they", "them", "he", "she", "then", "while",
    "after", "before", "and", "but", "into", "onto", "from", "up", "down", "near", "during", "by", "as",
    "natural", "naturally", "body", "full", "whole", "style", "variation", "variant", "copy", "unreal", "unity",
    "mixamo", "blender", "metahuman", "rig", "mapped", "joints", "coverage", "core",
}


def _words(text: str) -> list[str]:
    normalized = str(text or "").casefold().replace("ي", "ی").replace("ك", "ک").replace("ـ", "")
    normalized = normalized.replace("\u200c", " ").replace("&", " and ")
    return re.findall(r"[a-z0-9]+|[\u0600-\u06ff]+", normalized)


def clean_motion_name(label: str) -> str:
    value = str(label or "").strip().replace("\\", " ").replace("/", " ")
    value = re.sub(r"\.(?:fbx|glb|gltf|bvh|npz)$", "", value, flags=re.I)
    value = value.replace("_", " ").replace("-", " ").replace("–", " ").replace("—", " ")
    value = re.sub(r"\s+", " ", value).strip(" .")
    if not value:
        value = "Imported Motion"
    words = value.split()
    titled = []
    for index, word in enumerate(words):
        lower = word.casefold()
        corrected = _CORRECTIONS.get(lower)
        if corrected:
            titled.append(corrected)
        elif index and lower in _SMALL_WORDS:
            titled.append(lower)
        elif re.fullmatch(r"\d+(?:st|nd|rd|th)?", lower):
            titled.append(lower)
        else:
            titled.append(word[:1].upper() + word[1:].lower())
    value = " ".join(titled)
    value = re.sub(r"\bTurining\b", "Turning", value)
    value = re.sub(r"\bCpr\b", "CPR", value)
    return value[:160].strip()


def _source_parts(source_name: str) -> tuple[str, list[str]]:
    raw = str(source_name or "").replace("\\", "/")
    basename = PurePosixPath(raw).name
    stem = re.sub(r"\.[^.]+$", "", basename)
    clean = re.sub(r"[_-]+", " ", stem)
    return stem, _words(clean)


def _variant_hint(label: str, source_name: str) -> str:
    stem, source_words = _source_parts(source_name)
    label_words = set(_words(label))
    relevant = []
    numbers = []
    for token in source_words:
        if token.isdigit():
            if token not in label_words:
                numbers.append(token)
            continue
        numbered = re.fullmatch(r"([a-z]+)(\d+)", token)
        if numbered:
            base, suffix = numbered.groups()
            if base in label_words:
                continue
            token = base
            if suffix not in label_words:
                numbers.append(suffix)
        if token in _SOURCE_NOISE or token in label_words or len(token) < 2:
            continue
        expanded = _SOURCE_WORDS.get(token, token.title())
        if expanded.casefold() not in {part.casefold() for part in relevant}:
            relevant.append(expanded)
    if numbers:
        number = numbers[-1]
        if relevant:
            relevant.append(f"Variation {number}")
        else:
            relevant.append(f"Variation {number}")
    hint = " ".join(relevant)
    if not hint and stem:
        normalized_stem = re.sub(r"\bW\b", "With", clean_motion_name(stem), flags=re.I)
        if set(_words(normalized_stem)) != set(_words(label)):
            hint = normalized_stem
    return hint[:55].strip()


def unique_motion_name(label: str, source_name: str = "", used_names=()) -> str:
    """Clean a title and disambiguate it against names already in the library."""
    base = _catalog_base_name(label, source_name)
    used = {str(value).casefold() for value in used_names}
    candidate = base
    if candidate.casefold() in used:
        hint = _variant_hint(base, source_name)
        if hint:
            candidate = f"{base} — {hint}"
        if candidate.casefold() in used:
            index = 2
            while f"{base} — Copy {index}".casefold() in used:
                index += 1
            candidate = f"{base} — Copy {index}"
    return candidate[:160]


def unique_catalog_names(records: list[dict]) -> list[str]:
    """Assign stable, unique display names in the library's existing row order."""
    counts = Counter(_catalog_base_name(item.get("label", ""), item.get("source_name", "")).casefold() for item in records)
    used: set[str] = set()
    names = []
    for item in records:
        base = _catalog_base_name(item.get("label", ""), item.get("source_name", ""))
        source = str(item.get("source_name", ""))
        if counts[base.casefold()] > 1:
            hint = _variant_hint(base, source)
            candidate = f"{base} — {hint}" if hint else base
        else:
            candidate = base
        if candidate.casefold() in used:
            index = 2
            while f"{base} — Copy {index}".casefold() in used:
                index += 1
            candidate = f"{base} — Copy {index}"
        candidate = candidate[:160]
        used.add(candidate.casefold())
        names.append(candidate)
    return names


def _catalog_base_name(label: str, source_name: str = "") -> str:
    base = clean_motion_name(label)
    match = re.fullmatch(r"(?:variation|variant)\s+(\w+)", base, re.I)
    if not match:
        return base
    ordinal = _ORDINALS.get(match.group(1).casefold(), match.group(1))
    stem, _ = _source_parts(source_name)
    stem = re.sub(r"(?:[_ -]+)(?:\d+|one|two|three|four|five|six|seven|eight|nine)$", "", stem, flags=re.I)
    source_title = clean_motion_name(stem)
    if not source_title or source_title.casefold() == base.casefold():
        return base
    return f"{source_title} — Variation {ordinal}"[:160]


def search_cues(label: str, source_name: str = "") -> list[str]:
    text = f"{label} {_source_parts(source_name)[0]}"
    words = set(_words(text))
    cues = [str(label).strip()]
    for triggers, phrases in _SEARCH_FAMILIES:
        if words.intersection(triggers):
            cues.extend(phrases)
    for group in _CUE_GROUPS:
        if words.intersection(group):
            cues.extend(group)
    # Keep useful object, posture, direction, and style words that are explicitly
    # present in a label or source filename, but omit file/rig boilerplate.
    for token in _words(text):
        if token in _SEARCH_STOP or token.isdigit() or len(token) < 3:
            continue
        if token not in {cue.casefold() for cue in cues}:
            cues.append(token)
    result = []
    seen = set()
    for cue in cues:
        cue = re.sub(r"\s+", " ", cue).strip(" ,.;")
        key = cue.casefold()
        if cue and key not in seen:
            seen.add(key)
            result.append(cue)
    return result[:40]


def _motion_summary(label: str, source_name: str = "") -> str:
    value = label.strip()
    low = f"{value} {source_name}".casefold().replace("_", " ").replace("-", " ")
    if re.search(r"\b(?:idle|standing)\s+to\s+(?:walk|walking)\b", low):
        return f"A transition from standing idle into a walking movement ({value})."
    if re.search(r"\b(?:walk|walking|crouch|crouched|sitting|sit)\s+to\s+(?:stand|standing)\b", low):
        return f"A get-up transition from a lower or seated posture to standing ({value})."
    if re.search(r"\b(?:stand|standing)\s+to\s+(?:sit|sitting|kneel|kneeling|crouch|crouching)\b", low):
        return f"A transition from standing into a seated, kneeling, or crouched posture ({value})."
    if "hip hop" in low and re.search(r"\b(?:dance|dancing|bboy|move)\b", low):
        return f"A hip-hop dance performance with the arm and body actions named in the clip title ({value})."
    if "jump" in low and re.search(r"\b(?:walk|walking|run|running|crouch|crouching)\b", low):
        context = " backward" if re.search(r"\b(?:backward|backwards|reverse)\b", low) else " forward" if re.search(r"\b(?:forward|ahead)\b", low) else ""
        return f"A jump performed during{context} travel, with the transition named in the clip title ({value})."
    active_idle_action = re.search(
        r"\b(?:walk|walking|run|running|jog|jump|turn|turning|cast|casting|pitch|pitching|swing|swinging|"
        r"attack|attacking|fight|fighting|dance|dancing|hit|hitting|shoot|shooting|fire|firing|throw|throwing|"
        r"climb|climbing|fall|falling|sit down|stand up|drink|drinking|eat|eating|open|opening|close|closing)\b",
        low,
    )
    if "idle" in low and not re.search(r"\bto\b", low) and not active_idle_action:
        return f"A stationary idle performance while the character remains in a resting or ready pose ({value})."
    if re.search(r"\b(?:cpr|resuscitation)\b", low):
        return f"A first-aid CPR sequence performed on a person in the position named in the clip title ({value})."
    if re.search(r"\b(?:cartwheel|back\s*flip|backflip|somersault|handstand)\b", low):
        return f"An acrobatic movement or transition featuring the named flip, cartwheel, or inverted pose ({value})."
    if re.search(r"\b(?:baseball|soccer|football|goalkeeper|goalie|batter)\b", low):
        return f"A sport-specific performance with the ball, role, and movement described by the clip title ({value})."
    if re.search(r"\b(?:workout|exercise|fitness|squat|bicep curl|crunch)\b", low):
        return f"A fitness or exercise movement targeting the posture and body action named in the clip title ({value})."
    if re.search(r"\b(?:breakdance|break\s*dance|belly\s*dance|bellydance|dancing|dance|bboy)\b", low):
        return f"A dance performance with the style, arm movement, and floorwork named in the clip title ({value})."
    has_locomotion = re.search(r"\b(?:walk|walking|run|running|jog|jogging|sprint|sprinting)\b", low)
    has_weapon_action = re.search(r"\b(?:aim|aiming|shoot|shooting|fire|firing|reload|reloading|draw|drawing)\b", low)
    if re.search(r"\b(?:rifle|pistol|gun|sword|spear|weapon|bow)\b", low) and (has_weapon_action or not has_locomotion):
        return f"An armed character action; the named weapon, stance, direction, and handling are specified in the title ({value})."
    if re.search(r"\b(?:dodge|dodging|evade|evading|escape|projectile|projectiles)\b", low):
        return f"An evasive movement that avoids the attack or obstacle named in the clip title ({value})."
    if re.search(r"\b(?:walk|walking|stride|stroll)\b", low):
        direction = " backward" if re.search(r"\b(?:backward|backwards|reverse)\b", low) else " forward" if re.search(r"\b(?:forward|ahead)\b", low) else ""
        return f"A{direction} walking gait with the additional posture or prop details named in the clip title ({value})."
    if re.search(r"\b(?:run|running|jog|jogging|sprint|sprinting)\b", low):
        direction = " backward" if re.search(r"\b(?:backward|backwards|reverse)\b", low) else " forward" if re.search(r"\b(?:forward|ahead)\b", low) else ""
        return f"A{direction} running gait, with its pace and other details specified by the clip title ({value})."
    if re.search(r"\b(?:turn|turning|rotate|pivot)\b", low):
        direction = " to the left" if "left" in low else " to the right" if "right" in low else ""
        angle = re.search(r"\b(\d{2,3})\s*(?:degree|degrees|deg)?\b", low)
        amount = f" through {angle.group(1)} degrees" if angle else ""
        return f"A turning movement{amount}{direction}; any stance or prop is stated in the title ({value})."
    if re.search(r"\b(?:jump|jumping|leap|leaping|hop|hopping)\b", low):
        return f"A jump or leap sequence, including the direction and landing details named in the title ({value})."
    if re.search(r"\b(?:fall|falling|stumble|stumbling|knockdown|knocked)\b", low):
        return f"A fall, stumble, or knockdown sequence with the impact context stated in the title ({value})."
    if re.search(r"\b(?:hit|hitting|impact|reaction|attacked|attack|attacking|defend|blocking|block)\b", low):
        return f"A combat or impact response/action; the target, direction, and held item are identified by the title ({value})."
    if re.search(r"\b(?:punch|punching|kick|kicking|fight|fighting|combat|strike|striking)\b", low):
        return f"A combat movement or strike; the named technique, target, stance, and direction come from the title ({value})."
    if re.search(r"\b(?:reach|reaching|stretch|extending)\b", low):
        return f"A reaching or extending action directed toward the target or prop named in the clip title ({value})."
    if re.search(r"\b(?:hold|holding|carry|carrying|grip|grabbing|grab)\b", low):
        return f"A handling action in which the character holds, carries, or grabs the item named in the clip title ({value})."
    if re.search(r"\b(?:drink|drinking|sip|sipping|eat|eating|bite|biting|chew|chewing)\b", low):
        return f"An eating or drinking action with the food, drink, and posture specified by the clip title ({value})."
    if re.search(r"\b(?:talk|talking|speak|speaking|conversation|phone)\b", low):
        return f"A conversational performance; the speaking or phone-use context is stated in the clip title ({value})."
    if re.search(r"\b(?:handshake|shaking hands)\b", low):
        return f"A greeting or handshake action between characters ({value})."
    if re.search(r"\b(?:agree|agreeing|acknowledge|acknowledging|gesture|pointing|nodding|salute|waving)\b", low):
        return f"A communication gesture or social response with the action and posture named in the title ({value})."
    if re.search(r"\b(?:laugh|laughing|cry|crying|smile|smiling|angry|anger|sad|fear|surprised)\b", low):
        return f"An expressive performance showing the emotion or reaction named in the clip title ({value})."
    if re.search(r"\bto\b", low):
        return f"A full-body transition between the two actions or poses named in the clip title ({value})."
    return f"A full-body sequence showing the character performing {value.lower()}."


def _rig_summary(description: str) -> str:
    text = str(description or "").replace("\ufffd", " ")
    if re.search(r"\bsearch cues\s*:", text, re.I):
        text = ""
    profile = re.search(r"\b(mixamo|unity|unreal|metahuman|blender|generic)\s+rig\b", text, re.I)
    joints = re.search(r"(\d+)\s+mapped\s+joints?", text, re.I)
    coverage = re.search(r"(\d+(?:\.\d+)?)\s*%\s+core\s+coverage", text, re.I)
    facts = []
    if profile:
        facts.append(f"{profile.group(1).title()} humanoid rig")
    if joints:
        facts.append(f"{int(joints.group(1))} mapped joints")
    if coverage:
        amount = float(coverage.group(1))
        facts.append(f"{amount:g}% core-bone coverage")
    if facts:
        return "; ".join(facts)
    if text.strip():
        return re.sub(r"\s+", " ", text).strip()[:300]
    return ""


def describe_motion(label: str, source_name: str = "", existing_description: str = "") -> str:
    """Create a concise description, searchable synonyms, and preserved rig facts."""
    title = clean_motion_name(label)
    parts = [_motion_summary(title, source_name)]
    cues = search_cues(title, source_name)
    if cues:
        parts.append("Search cues: " + ", ".join(cues) + ".")
    rig = _rig_summary(existing_description)
    if rig:
        parts.append("Rig metadata: " + rig + ".")
    source_stem = _source_parts(source_name)[0]
    if source_stem and not source_stem.casefold().replace("_", " ") in title.casefold():
        parts.append("Source clip: " + re.sub(r"[_-]+", " ", source_stem).strip() + ".")
    return " ".join(parts)[:1000]


def curate_catalog(records: list[dict]) -> list[dict]:
    """Return copied records with stable names and descriptions for all clips."""
    names = unique_catalog_names(records)
    curated = []
    for item, name in zip(records, names):
        result = dict(item)
        result["label"] = name
        result["description"] = describe_motion(name, item.get("source_name", ""), item.get("description", ""))
        curated.append(result)
    return curated

