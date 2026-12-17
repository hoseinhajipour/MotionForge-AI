import json
import subprocess
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from backend.core.config import MIXAMO_DATA_DIR


DATASET_ID = "tanish434/Mixamo-Animations-Characters"
DATASET_REVISION = "a150dcfc95c447ded9dc6f7012489aa817118d48"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
_MAX_INDEX_BYTES = 5 * 1024 * 1024
_MAX_CLIP_BYTES = 50 * 1024 * 1024
_USER_AGENT = "MotionForgeAI-local-dataset-import/0.1"


class MixamoDatasetError(RuntimeError):
    pass


def _request_bytes(url: str, max_bytes: int) -> bytes:
    request = Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urlopen(request, timeout=60) as response:
            length = response.headers.get("Content-Length")
            if length and int(length) > max_bytes:
                raise MixamoDatasetError("The requested Mixamo file exceeds the download size limit.")
            content = response.read(max_bytes + 1)
    except MixamoDatasetError:
        raise
    except (HTTPError, URLError, TimeoutError, OSError) as error:
        content = _request_bytes_with_curl(url, max_bytes, error)
    if len(content) > max_bytes:
        raise MixamoDatasetError("The requested Mixamo file exceeds the download size limit.")
    return content


def _request_bytes_with_curl(url: str, max_bytes: int, original_error: Exception) -> bytes:
    try:
        result = subprocess.run(
            [
                "curl.exe",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--max-time",
                "60",
                "--max-filesize",
                str(max_bytes + 1),
                "--range",
                f"0-{max_bytes}",
                "--user-agent",
                _USER_AGENT,
                url,
            ],
            capture_output=True,
            timeout=65,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MixamoDatasetError(
            f"Could not download from the Hugging Face dataset: {original_error}; curl fallback failed: {error}"
        ) from error
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise MixamoDatasetError(
            f"Could not download from the Hugging Face dataset: {detail or original_error}"
        )
    if len(result.stdout) > max_bytes:
        raise MixamoDatasetError("The requested Mixamo file exceeds the download size limit.")
    return result.stdout


def _load_index(filename: str) -> dict:
    index_path = MIXAMO_DATA_DIR / filename
    if index_path.is_file():
        return json.loads(index_path.read_text(encoding="utf-8"))
    url = f"{DATASET_URL}/resolve/{DATASET_REVISION}/{quote(filename)}"
    content = _request_bytes(url, _MAX_INDEX_BYTES)
    payload = json.loads(content)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path.with_suffix(".tmp")
    temporary_path.write_bytes(content)
    temporary_path.replace(index_path)
    return payload


def _catalog_data() -> tuple[dict, dict]:
    try:
        prompts = _load_index("animation_motion_prompts.json")
        frames = _load_index("animation_motion_frames.json")
    except (json.JSONDecodeError, OSError) as error:
        raise MixamoDatasetError(f"Could not read the cached Mixamo catalog: {error}") from error
    return prompts, frames


def list_mixamo_clips(query: str = "", limit: int = 30) -> dict:
    prompts, frames = _catalog_data()
    search = query.strip().casefold()
    clips = []
    for filename, details in prompts.items():
        label = str(details.get("description") or details.get("prompt") or Path(filename).stem)
        if search and search not in filename.casefold() and search not in label.casefold():
            continue
        local_path = MIXAMO_DATA_DIR / "animation_motion" / filename
        clips.append({
            "filename": filename,
            "label": label,
            "frames": int(frames.get(filename, 0)),
            "downloaded": local_path.is_file(),
        })
        if len(clips) >= limit:
            break
    return {"dataset_id": DATASET_ID, "total_count": len(prompts), "clips": clips}


def download_mixamo_clip(filename: str) -> tuple[Path, str]:
    prompts, _ = _catalog_data()
    if filename not in prompts or Path(filename).name != filename or not filename.lower().endswith(".fbx"):
        raise MixamoDatasetError("Choose an FBX clip listed in the Mixamo catalog.")

    clip_path = MIXAMO_DATA_DIR / "animation_motion" / filename
    if clip_path.is_file() and 0 < clip_path.stat().st_size <= _MAX_CLIP_BYTES:
        label = str(prompts[filename].get("description") or prompts[filename].get("prompt") or Path(filename).stem)
        return clip_path, label

    url = f"{DATASET_URL}/resolve/{DATASET_REVISION}/animation_motion/{quote(filename)}"
    content = _request_bytes(url, _MAX_CLIP_BYTES)
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = clip_path.with_suffix(".fbx.part")
    temporary_path.write_bytes(content)
    temporary_path.replace(clip_path)
    label = str(prompts[filename].get("description") or prompts[filename].get("prompt") or Path(filename).stem)
    return clip_path, label
