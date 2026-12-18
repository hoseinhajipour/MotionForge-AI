import base64
import hashlib
import json
import re
import shutil
import os
import subprocess
import uuid
import logging
import sys
import importlib.util
import threading
from urllib.request import urlopen
from functools import lru_cache
from typing import Literal
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

import numpy as np
from fastapi import APIRouter, BackgroundTasks, UploadFile, File, Form, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from backend.services.export_service import convert_animated_glb

from animation.procedural import generate_procedural_motion
from animation.expression import express_body, express_hands, resolve_prompt_emotion
from animation.motion_path import apply_motion_path
from animation.timeline_compose import compose_timeline, resample
from motionforge.catalog_text import describe_motion, unique_motion_name
from backend.core.config import (
    DATA_DIR,
    MAX_MOCAP_VIDEO_BYTES,
    FACE_LANDMARKER_MODEL,
    MOCAP_DIR,
    POSE_LANDMARKER_MODEL,
)
from backend.database.db import (
    SessionLocal,
    CharacterRecord,
    ProjectRecord,
    AnimationRecord,
    MotionCaptureJobRecord,
    MotionDatasetRecord,
    TrainingStatusRecord,
)
from backend.schemas.api import (
    CharacterRename,
    GenerateRequest,
    PoseEdit,
    MixamoClipRequest,
    ProjectCreate,
    ProjectRename,
    ThumbnailUpload,
)
from backend.services.character_analysis import analyze_character, has_facial_animation_data
from backend.services.export_service import blender_export_status, find_blender, write_blender_script
from backend.services.fbx_importer import run_fbx_import
from backend.services.glb_preview import prepare_glb_preview
from backend.services.local_motion_model import dataset_signature, generate_local_motion, train_local_model
from backend.services.mixamo_hub import (
    DATASET_URL,
    MixamoDatasetError,
    download_mixamo_clip,
    list_mixamo_clips,
)
from rigging.canonical_skeleton import CANONICAL_JOINTS, FACE_CHANNELS
from rigging.constraints import BOUNDS, constrain, apply_keys

router = APIRouter()
_FACE_LANDMARKER_LOCK = threading.Lock()
_FACE_LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
_FACE_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


@router.get("/agent/capabilities")
def agent_capabilities():
    """Describe the local API and the motion workflows available to agent clients."""
    return {
        "product": "MotionForge AI",
        "local_only": True,
        "editor_url": "http://127.0.0.1:5173",
        "api_docs_url": "http://127.0.0.1:8010/docs",
        "api_base": "/api",
        "operations": {
            "import_character": "POST /characters/import (GLB)",
            "list_characters": "GET /characters",
            "list_projects": "GET /projects",
            "generate_animation": "POST /animations/generate",
            "get_animation": "GET /animations/{animation_id}",
            "project_history": "GET /projects/{project_id}/animations",
            "training_status": "GET /training/status",
            "import_motion_folder": "POST /training/datasets/batch",
            "train_gen5_library": "POST /training/gen5/train",
        },
        "generation_limits": {
            "duration_seconds": [0.1, 60],
            "fps": [12, 120],
            "sequence_actions": 8,
            "timeline_segments": 64,
        },
        "available_models": {
            "library": "Clip retrieval with procedural fallback",
            "gen5": "Simultaneous locomotion and upper-body gestures",
            "gen4": "Standalone learned motion decoder",
            "gen3": "Local motion guide planning and contact refinement",
        },
        "player_controller_preset": [
            "Standing Idle", "Normal Walk", "Run Forward", "Jump Up",
            "Crouch Idle", "Crouched Walk", "Death From Standing Idle",
        ],
        "export": {
            "animated_glb": "Use Export GLB in the studio editor",
            "animated_fbx": "Use Export FBX in the studio editor (Blender required)",
            "motion_data": "GET /animations/{animation_id} or the stored npz_path",
        },
    }
MAX_FBX_BYTES = 250 * 1024 * 1024
MAX_FBX_BATCH_BYTES = 2 * 1024 * 1024 * 1024
MAX_FBX_BATCH_FILES = 50
LOCAL_MODEL_PATH = DATA_DIR / "local_model" / "motion_model.npz"
GEN2_PATH = LOCAL_MODEL_PATH.with_name("gen2.npz")
GEN5_PATH = LOCAL_MODEL_PATH.with_name("gen5.npz")
GEN5_LIBRARY_PATH = LOCAL_MODEL_PATH.with_name("gen5_library.npz")
GEN4_PATH = LOCAL_MODEL_PATH.with_name("gen4.npz")
GEN3_PATH = LOCAL_MODEL_PATH.with_name("gen3.npz")


def _remove_animation_files(animation_ids: list[str]) -> None:
    for animation_id in animation_ids:
        for path in (DATA_DIR / "animations" / animation_id, DATA_DIR / "exports" / animation_id):
            if path.is_dir():
                shutil.rmtree(path)


def _dataset_path(value: str) -> str:
    path = Path(value)
    if path.parent.parent.name == "motion_datasets":
        return str(DATA_DIR / "motion_datasets" / path.parent.name / path.name)
    return value


def _dataset_payload(records: list[MotionDatasetRecord]) -> list[dict]:
    return [
        {
            "id": record.id,
            "source_name": record.source_name,
            "label": record.label,
            "description": record.description or "",
            "motion_path": _dataset_path(record.motion_path),
            "frame_count": record.frame_count,
            "source_fps": record.source_fps,
            "created_at": record.created_at.isoformat(),
        }
        for record in records
    ]


def recover_interrupted_training() -> None:
    """A training job is a child of this server. A restart leaves the row stuck on 'training'."""
    db = SessionLocal()
    try:
        stuck = db.query(TrainingStatusRecord).filter(TrainingStatusRecord.status == "training").all()
        for state in stuck:
            state.status = "failed"
            state.progress = 0.0
            state.message = "Training stopped because the server restarted before it finished."
            state.updated_at = datetime.utcnow()
        interrupted = (
            db.query(MotionCaptureJobRecord)
            .filter(MotionCaptureJobRecord.status.in_(("queued", "running")))
            .all()
        )
        for job in interrupted:
            job.status = "failed"
            job.progress = 0.0
            job.message = "Motion capture stopped because the server restarted before it finished."
            job.updated_at = datetime.utcnow()
        if stuck or interrupted:
            db.commit()
    finally:
        db.close()


def _set_training_state(status: str, progress: float, message: str, trained_signature: str | None = None, model="local") -> None:
    db = SessionLocal()
    state = db.get(TrainingStatusRecord,model)
    if not state:
        state = TrainingStatusRecord(id=model, status=status, progress=progress, message=message)
        db.add(state)
    else:
        state.status = status
        state.progress = progress
        state.message = message
        state.updated_at = datetime.utcnow()
    if trained_signature is not None:
        state.trained_signature = trained_signature
    db.commit()
    db.close()


def _run_local_training(signature: str) -> None:
    db = SessionLocal()
    records = db.query(MotionDatasetRecord).order_by(MotionDatasetRecord.created_at.asc()).all()
    datasets = _dataset_payload(records)
    db.close()
    try:
        def update_progress(progress: float) -> None:
            _set_training_state("training", progress, f"Training local model: {round(progress * 100)}%")

        train_local_model(datasets, LOCAL_MODEL_PATH, signature, update_progress)
        _set_training_state(
            "ready",
            1.0,
            f"Local model trained on {len(datasets)} motion clip(s).",
            trained_signature=signature,
        )
    except Exception as error:
        _set_training_state("failed", 0.0, f"Local training failed: {error}")


def _run_gen2_training(signature, model="gen2"):
    # Isolate PyTorch so its memory is released when the training job completes.
    import os
    try:
        with subprocess.Popen(
            [sys.executable,"-m",f"tools.train_{model}","--signature",signature],
            cwd=Path(__file__).resolve().parents[2],
            env=dict(os.environ,PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1"),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)
        ) as process:
            last = "Training stopped."
            for line in process.stdout:
                last = line.strip()
                progress = re.match(r"^([0-9.]+)% (.*)",last)
                if progress:
                    _set_training_state("training",float(progress[1])/100,progress[2],model=model)
            if process.wait():
                raise RuntimeError(last)
        _set_training_state("ready",1.,f"{model} training complete",signature,model=model)
    except Exception as error:
        _set_training_state("failed",0.,str(error),model=model)


MOCAP_VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def _mocap_job_payload(job: MotionCaptureJobRecord) -> dict:
    return {
        "id": job.id,
        "filename": job.filename,
        "label": job.label,
        "description": job.description or "",
        "source_fps": float(job.source_fps or 30.0),
        "status": job.status,
        "progress": float(job.progress or 0.0),
        "message": job.message or "",
        "dataset_ids": json.loads(job.dataset_ids) if job.dataset_ids else [],
        "frame_count": job.frame_count,
        "device": job.device,
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
    }


def _run_mocap_job(job_id: str) -> None:
    # The worker is a separate process: the pose model's GPU context is isolated
    # from the web server and progress is written straight to the database.
    import os
    try:
        with subprocess.Popen(
            [sys.executable, "-m", "tools.video_mocap", "--job", job_id],
            cwd=Path(__file__).resolve().parents[2],
            env=dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1"),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            for _line in process.stdout:
                pass
            process.wait()
    except Exception:  # noqa: BLE001 - the row is reconciled below.
        pass
    db = SessionLocal()
    try:
        job = db.get(MotionCaptureJobRecord, job_id)
        if job and job.status not in ("done", "failed"):
            job.status = "failed"
            job.progress = 0.0
            job.message = job.message or "Motion capture stopped before it finished."
            job.updated_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()


@router.get("/training/datasets")
def list_motion_datasets():
    db = SessionLocal()
    records = db.query(MotionDatasetRecord).order_by(MotionDatasetRecord.created_at.desc()).all()
    result = _dataset_payload(records)
    db.close()
    return {"datasets": result}


@router.get("/training/status")
def local_training_status():
    db = SessionLocal()
    records = db.query(MotionDatasetRecord).order_by(MotionDatasetRecord.created_at.asc()).all()
    datasets = _dataset_payload(records)
    state = db.get(TrainingStatusRecord,"gen3")
    library_state = db.get(TrainingStatusRecord,"gen5_library")
    active_state = db.query(TrainingStatusRecord).filter(TrainingStatusRecord.status=="training").first()
    db.close()
    signature = dataset_signature(datasets)
    info = {"ready":False,"can_train":importlib.util.find_spec("torch") is not None}
    if GEN3_PATH.is_file():
        try:
            from backend.services.gen3 import SCHEMA
            with np.load(GEN3_PATH,allow_pickle=False) as net:
                info.update(ready=bool(info["can_train"] and str(net["signature"])==signature and str(net["schema"])==SCHEMA),
                              epoch=int(net["best_epoch"]), metrics=json.loads(str(net["metrics"])))
        except (ValueError, KeyError, OSError):
            info["error"]="Cannot read Gen 3 model"
    standalone = {"ready":False}
    if GEN4_PATH.is_file():
        try:
            from motionforge.gen4 import load
            gen4 = load(GEN4_PATH,GEN4_PATH.stat().st_mtime_ns)
            standalone.update(ready=True, motions=len(gen4.catalog), labels=len(gen4.groups))
        except (OSError,ValueError,KeyError):
            standalone["error"]="Cannot read Gen 4 model"
    composed = {"ready":False}
    if GEN5_PATH.is_file():
        try:
            from motionforge.gen5 import load
            load(GEN5_PATH,GEN5_PATH.stat().st_mtime_ns)
            composed["ready"]=True
        except (OSError,ValueError,KeyError):
            composed["error"]="Cannot read Gen 5 model"
    library = {"ready":False,"training":library_state.status if library_state else "untrained",
               "progress":float(library_state.progress) if library_state else 0.0,
               "message":library_state.message if library_state else "Train on the local FBX library to add new motion prompts."}
    if GEN5_LIBRARY_PATH.is_file():
        try:
            from motionforge.gen5 import load_library
            adapter = load_library(GEN5_LIBRARY_PATH,GEN5_LIBRARY_PATH.stat().st_mtime_ns)
            library.update(ready=True,clips=adapter.trained_clips,stale=adapter.signature!=signature,
                           metrics=adapter.metrics,skipped_examples=adapter.skipped_examples)
        except (OSError,ValueError,KeyError):
            library["error"]="Cannot read Gen 5 motion-library weights"
    composed["library"] = library
    model_ready = info["ready"] or standalone["ready"] or composed["ready"]
    status = "ready" if model_ready else "untrained"
    visible_state = active_state or (library_state if library_state and library_state.status=="failed" else state)
    if visible_state and visible_state.status in ("training","failed"):
        status = visible_state.status
    return {
        "gen5":composed,
        "gen4":standalone,
        "gen3":info,
        "status": status,
        "progress": float(visible_state.progress) if visible_state else 0.0,
        "message": visible_state.message if visible_state else ("Gen 5 ready" if composed["ready"] else "Train a motion model with local clips."),
        "dataset_count": len(datasets),
        "model_ready": model_ready,
        "provider": "gen5" if composed["ready"] else "gen4" if standalone["ready"] else "gen3" if model_ready else ("local-library" if datasets else "procedural"),
        "blender_available": find_blender() is not None,
        "training_device": library.get("metrics",{}).get("device") or info.get("metrics",{}).get("device","auto"),
    }


def _process_motion_fbx(
    blender: str,
    fbx_path: Path,
    label: str,
    dataset_dir: Path,
    *,
    source_name: str | None = None,
    rig_profile: str = "auto",
) -> list[dict]:
    extract_path = dataset_dir / "extracted_motion.json"
    clips = run_fbx_import(blender, fbx_path, extract_path, rig_profile)
    if extract_path.is_file():
        extract_path.unlink()
    if not clips:
        raise ValueError("No animation actions were found in the FBX file.")
    source_display = source_name or fbx_path.name
    name_db = SessionLocal()
    try:
        used_names = {str(value) for (value,) in name_db.query(MotionDatasetRecord.label).all()}
    finally:
        name_db.close()
    created = []
    for clip_index, clip in enumerate(clips):
        body_values = np.asarray(clip["body_rotations"], dtype=np.float32)
        root_values = np.asarray(clip["root_translation"], dtype=np.float32)
        if (
            body_values.ndim != 3
            or body_values.shape[1:] != (len(CANONICAL_JOINTS), 3)
            or body_values.shape[0] < 2
        ):
            raise ValueError(f"Animation action '{clip.get('action', clip_index)}' has invalid motion data.")
        if root_values.shape != (body_values.shape[0], 3):
            raise ValueError(f"Animation action '{clip.get('action', clip_index)}' has invalid root motion.")
        if not np.isfinite(body_values).all() or not np.isfinite(root_values).all():
            raise ValueError(f"Animation action '{clip.get('action', clip_index)}' contains invalid numeric values.")
        body = np.zeros((body_values.shape[0], len(CANONICAL_JOINTS), 6), dtype=np.float32)
        body[:, :, :3] = body_values
        dataset_id = str(uuid.uuid4())
        motion_path = dataset_dir / f"{dataset_id}.npz"
        np.savez_compressed(
            motion_path,
            body_rotations=body,
            root_translation=root_values,
            root_translation_units=np.asarray("meters"),
        )
        clip_label = label
        if len(clips) > 1:
            action_name = str(clip.get("action", "")).strip()
            if action_name:
                clip_label = f"{label} {action_name[:80]}"[:160]
        clip_label = unique_motion_name(clip_label, source_display, used_names)
        used_names.add(clip_label)
        rig_summary = (
            f"{clip.get('source_profile', 'generic').title()} rig · "
            f"{clip.get('mapped_joints', 0)} mapped joints · "
            f"{round(float(clip.get('mapping_confidence', 0)) * 100)}% core coverage"
        )
        created.append(MotionDatasetRecord(
            id=dataset_id,
            source_name=source_display,
            label=clip_label,
            description=describe_motion(clip_label, source_display, rig_summary),
            file_path=str(fbx_path),
            motion_path=str(motion_path),
            frame_count=int(body.shape[0]),
            source_fps=float(clip.get("fps", 30.0)),
        ))
    db = SessionLocal()
    try:
        db.add_all(created)
        db.commit()
        return _dataset_payload(created)
    finally:
        db.close()


@router.get("/training/mixamo/catalog")
def mixamo_catalog(query: str = "", limit: int = Query(default=30, ge=1, le=100)):
    try:
        return list_mixamo_clips(query, limit)
    except MixamoDatasetError as error:
        raise HTTPException(502, str(error)) from error


@router.post("/training/mixamo/download")
def download_mixamo_dataset_clip(request: MixamoClipRequest):
    try:
        clip_path, label = download_mixamo_clip(request.filename)
    except MixamoDatasetError as error:
        raise HTTPException(502, str(error)) from error
    return {
        "filename": clip_path.name,
        "label": label,
        "downloaded": True,
        "source": DATASET_URL,
    }


@router.post("/training/mixamo/import")
def import_mixamo_dataset_clip(request: MixamoClipRequest):
    blender = find_blender()
    if not blender:
        raise HTTPException(
            503,
            "Blender is required to convert FBX clips into local motion data. Install Blender and set BLENDER_EXECUTABLE.",
        )
    try:
        source_path, catalog_label = download_mixamo_clip(request.filename)
    except MixamoDatasetError as error:
        raise HTTPException(502, str(error)) from error

    batch_id = str(uuid.uuid4())
    dataset_dir = DATA_DIR / "motion_datasets" / batch_id
    dataset_dir.mkdir(parents=True, exist_ok=False)
    local_fbx_path = dataset_dir / source_path.name
    try:
        shutil.copy2(source_path, local_fbx_path)
        result = _process_motion_fbx(
            blender,
            local_fbx_path,
            catalog_label,
            dataset_dir,
        )
        return {"datasets": result, "message": f"Added {len(result)} Mixamo clip(s) to the local dataset."}
    except subprocess.TimeoutExpired as error:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(422, "FBX extraction timed out. Try another motion clip.") from error
    except Exception as error:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(422, f"Could not import Mixamo motion: {error}") from error


@router.post("/training/datasets")
def add_motion_dataset(
    file: UploadFile = File(...),
    label: str = Form(...),
    rig_profile: Literal["auto", "mixamo", "unity", "unreal"] = Form("auto"),
):
    blender = find_blender()
    if not blender:
        raise HTTPException(
            503,
            "Blender is required to read FBX animations. Install Blender and set BLENDER_EXECUTABLE, then retry.",
        )
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() != ".fbx":
        raise HTTPException(400, "Only FBX animation files can be added to the local dataset.")
    clean_label = label.strip()
    if not clean_label or len(clean_label) > 160:
        raise HTTPException(400, "Enter a motion label between 1 and 160 characters.")

    batch_id = str(uuid.uuid4())
    dataset_dir = DATA_DIR / "motion_datasets" / batch_id
    dataset_dir.mkdir(parents=True, exist_ok=False)
    fbx_path = dataset_dir / filename
    size = 0
    try:
        with fbx_path.open("wb") as target:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_FBX_BYTES:
                    raise HTTPException(413, "FBX file exceeds the 250 MB upload limit.")
                target.write(chunk)
        if size == 0:
            raise HTTPException(400, "The uploaded FBX file is empty.")
        result = _process_motion_fbx(blender, fbx_path, clean_label, dataset_dir, rig_profile=rig_profile)
        return {"datasets": result, "message": f"Added {len(result)} local motion clip(s)."}
    except subprocess.TimeoutExpired as error:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(422, "FBX extraction timed out. Try a shorter animation file.") from error
    except HTTPException:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise
    except Exception as error:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(422, f"Could not import FBX motion: {error}") from error
    finally:
        file.file.close()


def _infer_motion_label(relative_path: str) -> str:
    """Use action folders and filenames while ignoring engine/rig packaging folders."""
    normalized_path = relative_path.replace("\\", "/")
    path = PurePosixPath(normalized_path)
    ignored = {
        "fbx", "animations", "animation", "anim", "motions", "motion", "clips",
        "mixamo", "unity", "unreal", "ue4", "ue5", "humanoid", "mannequin",
        "manny", "metahuman", "character", "characters", "skeleton", "rig", "export",
        "ue", "epic", "take", "clip", "final", "a", "an", "the",
        "raw", "source", "original", "new", "import", "imports", "retargeted", "preview",
        "default", "library", "collection", "data", "assets", "content", "game", "locomotion",
    }
    parts = list(path.parts)
    if len(parts) >= 3:
        parts = parts[1:]  # The selected root folder is packaging context, not an action label.
    pieces = parts[:-1] + [path.stem]
    words: list[str] = []
    for piece in pieces:
        piece = re.sub(r"([a-z])([A-Z])", r"\1 \2", piece)
        candidates = re.findall(r"[A-Za-z]+|[0-9]+|[\u0600-\u06FF]+", piece)
        for word in candidates:
            clean = word.lower()
            if clean in ignored or clean in {"v1", "v2", "v3"} or clean.isdigit():
                continue
            if clean not in {item.lower() for item in words}:
                words.append(word)
    return (" ".join(words[:12]).strip() or path.stem.replace("_", " ").replace("-", " ").strip())[:120]


@router.post("/training/datasets/batch")
def add_motion_dataset_batch(
    files: list[UploadFile] = File(...),
    relative_paths: str = Form("[]"),
    rig_profile: Literal["auto", "mixamo", "unity", "unreal"] = Form("auto"),
):
    blender = find_blender()
    if not blender:
        raise HTTPException(
            503,
            "Blender is required to read FBX animations. Install Blender and set BLENDER_EXECUTABLE, then retry.",
        )
    if not files:
        raise HTTPException(400, "Choose a folder containing FBX animations.")
    if len(files) > MAX_FBX_BATCH_FILES:
        raise HTTPException(413, f"Import up to {MAX_FBX_BATCH_FILES} FBX files per batch.")
    try:
        submitted_paths = json.loads(relative_paths)
    except (TypeError, json.JSONDecodeError) as error:
        raise HTTPException(400, "Invalid folder paths.") from error
    if not isinstance(submitted_paths, list):
        raise HTTPException(400, "Invalid folder paths.")

    imported: list[dict] = []
    failed: list[dict] = []
    total_bytes = 0
    processed_files = 0
    try:
        for index, file in enumerate(files):
            processed_files += 1
            raw_path = str(submitted_paths[index]) if index < len(submitted_paths) else (file.filename or "")
            relative = raw_path.replace("\\", "/")
            relative_posix = PurePosixPath(relative)
            if relative_posix.is_absolute() or ".." in relative_posix.parts:
                relative = Path(file.filename or "animation.fbx").name
                relative_posix = PurePosixPath(relative)
            display_path = relative_posix.as_posix()
            filename = relative_posix.name
            if relative_posix.suffix.lower() != ".fbx":
                failed.append({"file": display_path, "error": "Only FBX animation files can be imported."})
                continue

            batch_id = str(uuid.uuid4())
            dataset_dir = DATA_DIR / "motion_datasets" / batch_id
            dataset_dir.mkdir(parents=True, exist_ok=False)
            fbx_path = dataset_dir / filename
            size = 0
            try:
                with fbx_path.open("wb") as target:
                    while True:
                        chunk = file.file.read(1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        total_bytes += len(chunk)
                        if size > MAX_FBX_BYTES:
                            raise ValueError("FBX file exceeds the 250 MB upload limit.")
                        if total_bytes > MAX_FBX_BATCH_BYTES:
                            raise ValueError("This folder batch exceeds the 2 GB upload limit.")
                        target.write(chunk)
                if size == 0:
                    raise ValueError("The FBX file is empty.")
                label = _infer_motion_label(display_path)
                datasets = _process_motion_fbx(
                    blender,
                    fbx_path,
                    label,
                    dataset_dir,
                    source_name=display_path,
                    rig_profile=rig_profile,
                )
                imported.extend(datasets)
            except Exception as error:
                shutil.rmtree(dataset_dir, ignore_errors=True)
                failed.append({"file": display_path, "error": str(error)[:500]})
                if total_bytes > MAX_FBX_BATCH_BYTES:
                    for remaining in files[index + 1:]:
                        failed.append({"file": str(remaining.filename or "animation.fbx"),
                                       "error": "Skipped because the folder batch exceeded the 2 GB limit."})
                    break
        return {
            "datasets": imported,
            "failed": failed,
            "message": f"Imported {len(imported)} motion clip(s) from {processed_files - len(failed)} FBX file(s); {len(failed)} file(s) need attention.",
        }
    finally:
        for file in files:
            file.file.close()


@router.delete("/training/datasets/{dataset_id}")
def delete_motion_dataset(dataset_id: str):
    db = SessionLocal()
    record = db.query(MotionDatasetRecord).filter(MotionDatasetRecord.id == dataset_id).first()
    if not record:
        db.close()
        raise HTTPException(404, "Motion dataset clip not found.")
    source_path = Path(record.file_path)
    motion_path = Path(record.motion_path)
    db.delete(record)
    remaining_source = (
        db.query(MotionDatasetRecord)
        .filter(MotionDatasetRecord.file_path == str(source_path), MotionDatasetRecord.id != dataset_id)
        .count()
    )
    db.commit()
    db.close()
    if motion_path.is_file():
        motion_path.unlink()
    if not remaining_source and source_path.parent.is_dir():
        shutil.rmtree(source_path.parent, ignore_errors=True)
    return {"deleted": True, "dataset_id": dataset_id}


@router.post("/training/model/train")
def train_personal_model(background_tasks: BackgroundTasks, model: Literal["gen3"]="gen3"):
    db = SessionLocal()
    records = db.query(MotionDatasetRecord).order_by(MotionDatasetRecord.created_at.asc()).all()
    datasets = _dataset_payload(records)
    if not datasets:
        db.close()
        raise HTTPException(400, "Add at least one FBX motion clip before training.")
    if (len(datasets)<12 or importlib.util.find_spec("torch") is None):
        db.close()
        raise HTTPException(400,"Gen 3 requires PyTorch and at least 12 clips.")
    state = db.get(TrainingStatusRecord,model)
    if db.query(TrainingStatusRecord).filter(TrainingStatusRecord.status=="training").first():
        db.close()
        raise HTTPException(409, "Local model training is already running.")
    signature = dataset_signature(datasets)
    if not state:
        state = TrainingStatusRecord(id=model, status="training", progress=0.0, message="Training queued.")
        db.add(state)
    else:
        state.status = "training"
        state.progress = 0.0
        state.message = "Training queued."
        state.updated_at = datetime.utcnow()
    db.commit()
    db.close()
    background_tasks.add_task(_run_gen2_training, signature, model)
    return {"status": "training", "message": f"Training started with {len(datasets)} motion clip(s)."}


@router.post("/training/gen5/train")
def train_gen5_motion_library(background_tasks: BackgroundTasks):
    db = SessionLocal()
    records = db.query(MotionDatasetRecord).order_by(MotionDatasetRecord.created_at.asc()).all()
    datasets = _dataset_payload(records)
    if not datasets:
        db.close()
        raise HTTPException(400, "Import at least one FBX motion before training Gen 5.")
    if importlib.util.find_spec("torch") is None:
        db.close()
        raise HTTPException(503, "PyTorch is required to train the Gen 5 motion library.")
    if db.query(TrainingStatusRecord).filter(TrainingStatusRecord.status=="training").first():
        db.close()
        raise HTTPException(409, "Another local model training job is already running.")
    signature = dataset_signature(datasets)
    state = db.get(TrainingStatusRecord,"gen5_library")
    if not state:
        state = TrainingStatusRecord(id="gen5_library",status="training",progress=0.0,
                                     message="Gen 5 motion-library training queued.")
        db.add(state)
    else:
        state.status="training"
        state.progress=0.0
        state.message="Gen 5 motion-library training queued."
        state.updated_at=datetime.utcnow()
    db.commit()
    db.close()
    background_tasks.add_task(_run_gen2_training,signature,"gen5_library")
    return {"status":"training","clips":len(datasets),
            "message":f"Gen 5 motion-library training started with {len(datasets)} clip(s)."}


@router.get("/training/mocap/jobs")
def list_mocap_jobs(limit: int = Query(default=20, ge=1, le=100)):
    db = SessionLocal()
    jobs = (
        db.query(MotionCaptureJobRecord)
        .order_by(MotionCaptureJobRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    result = [_mocap_job_payload(job) for job in jobs]
    db.close()
    return {
        "jobs": result,
        "pose_model_available": POSE_LANDMARKER_MODEL.is_file(),
        "max_video_bytes": MAX_MOCAP_VIDEO_BYTES,
    }


@router.post("/training/mocap")
def upload_mocap_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    label: str = Form(...),
    description: str = Form(""),
    source_fps: float = Form(30.0),
):
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in MOCAP_VIDEO_SUFFIXES:
        raise HTTPException(400, "Upload an MP4, MOV, AVI, MKV, M4V or WEBM video.")
    clean_label = label.strip()
    if not clean_label or len(clean_label) > 160:
        raise HTTPException(400, "Enter a motion label between 1 and 160 characters.")
    if not POSE_LANDMARKER_MODEL.is_file():
        raise HTTPException(
            503,
            "The pose model is missing. Place a pose_landmarker .task file under storage/models.",
        )
    source_fps = min(max(float(source_fps or 30.0), 5.0), 60.0)

    job_id = str(uuid.uuid4())
    job_dir = MOCAP_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    video_path = job_dir / f"source{suffix}"
    size = 0
    try:
        with video_path.open("wb") as target:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_MOCAP_VIDEO_BYTES:
                    raise HTTPException(413, "Video exceeds the 500 MB upload limit.")
                target.write(chunk)
        if size == 0:
            raise HTTPException(400, "The uploaded video is empty.")
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as error:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(422, f"Could not store the uploaded video: {error}") from error
    finally:
        file.file.close()

    db = SessionLocal()
    try:
        job = MotionCaptureJobRecord(
            id=job_id,
            filename=filename,
            label=clean_label,
            description=description.strip()[:1000],
            source_fps=source_fps,
            status="queued",
            progress=0.0,
            message="Motion capture queued.",
        )
        db.add(job)
        db.commit()
        payload = _mocap_job_payload(job)
    finally:
        db.close()
    background_tasks.add_task(_run_mocap_job, job_id)
    return {"job": payload, "message": "Motion capture queued."}


@router.delete("/training/mocap/jobs/{job_id}")
def delete_mocap_job(job_id: str):
    db = SessionLocal()
    job = db.get(MotionCaptureJobRecord, job_id)
    if not job:
        db.close()
        raise HTTPException(404, "Motion capture job not found.")
    if job.status in ("queued", "running"):
        db.close()
        raise HTTPException(409, "Wait for the motion capture job to finish before deleting it.")
    db.delete(job)
    db.commit()
    db.close()
    shutil.rmtree(MOCAP_DIR / job_id, ignore_errors=True)
    return {"deleted": True, "job_id": job_id}


@router.post("/characters/import")
async def import_character(file: UploadFile = File(...), assets: list[UploadFile] | None = File(default=None)):
    extension = Path(file.filename).suffix.lower()
    if extension not in {".glb", ".gltf", ".fbx", ".blend"}:
        raise HTTPException(400, "Unsupported character format")
    if extension != ".glb":
        raise HTTPException(501, "Import of this format requires Blender or a compatible provider")

    character_id = str(uuid.uuid4())
    character_dir = DATA_DIR / "characters" / character_id
    character_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = Path(file.filename).name
    asset_paths = []
    for asset in assets or []:
        relative_name = PurePosixPath((asset.filename or "").replace("\\", "/"))
        if not relative_name.parts or relative_name.is_absolute() or ".." in relative_name.parts:
            raise HTTPException(400, "Invalid texture asset path")
        if relative_name == PurePosixPath(safe_filename):
            raise HTTPException(400, "Texture asset cannot overwrite the character model")
        asset_paths.append((asset, relative_name))
    character_path = character_dir / safe_filename
    with character_path.open("wb") as destination:
        shutil.copyfileobj(file.file, destination)
    for asset, relative_name in asset_paths:
        asset_path = character_dir.joinpath(*relative_name.parts)
        asset_path.parent.mkdir(parents=True, exist_ok=True)
        with asset_path.open("wb") as destination:
            shutil.copyfileobj(asset.file, destination)

    manifest = analyze_character(character_path)
    character_root = character_dir.resolve()
    manifest["missing_external_images"] = []
    for uri in manifest["external_images"]:
        parsed_uri = urlparse(uri)
        relative_image = PurePosixPath(unquote(parsed_uri.path).replace("\\", "/"))
        candidate = (character_root / Path(*relative_image.parts)).resolve()
        if parsed_uri.scheme or relative_image.is_absolute() or character_root not in candidate.parents or not candidate.is_file():
            manifest["missing_external_images"].append(uri)
    manifest["id"] = character_id
    manifest["name"] = safe_filename
    manifest["created_at"] = datetime.utcnow().isoformat()

    db = SessionLocal()
    project_id = str(uuid.uuid4())
    manifest["default_project_id"] = project_id
    db.add(CharacterRecord(
        id=character_id,
        name=safe_filename,
        source_format=extension.lstrip("."),
        manifest_json=json.dumps(manifest),
        file_path=str(character_path),
    ))
    db.add(ProjectRecord(
        id=project_id,
        name=Path(safe_filename).stem or safe_filename,
        character_id=character_id,
    ))
    db.commit()
    db.close()
    return manifest


@router.get("/characters")
def list_characters():
    db = SessionLocal()
    records = db.query(CharacterRecord).order_by(CharacterRecord.created_at.desc()).all()
    result = [
        {
            "id": record.id,
            "name": record.name,
            "source_format": record.source_format,
            "manifest": json.loads(record.manifest_json),
            "thumbnail_url": f"/api/characters/{record.id}/thumbnail" if record.thumbnail_path and Path(record.thumbnail_path).is_file() else None,
        }
        for record in records
    ]
    db.close()
    return {"characters": result}


@router.put("/characters/{character_id}/model")
async def replace_character_model(character_id: str, file: UploadFile = File(...)):
    """Replace a local character with its client-side auto-rigged GLB."""
    if Path(file.filename or "").suffix.lower() != ".glb":
        raise HTTPException(400, "Only GLB character updates are supported")
    db = SessionLocal()
    record = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    if not record:
        db.close()
        raise HTTPException(404, "Character not found")
    path = Path(record.file_path)
    if not path.is_file():
        db.close()
        raise HTTPException(404, "Character model is missing")
    temporary = path.with_name(path.stem + ".rig-update.glb")
    try:
        temporary.write_bytes(await file.read())
        manifest = analyze_character(temporary)
        if not manifest.get("skeleton", {}).get("bone_count"):
            raise HTTPException(422, "The updated model still has no body rig")
        manifest.update({
            "id": record.id,
            "name": record.name,
            "created_at": record.created_at.isoformat() if record.created_at else datetime.utcnow().isoformat(),
            "rig_version": datetime.utcnow().timestamp(),
        })
        project = db.query(ProjectRecord).filter(ProjectRecord.character_id == record.id).first()
        if project:
            manifest["default_project_id"] = project.id
        os.replace(temporary, path)
        record.source_format = "glb"
        record.manifest_json = json.dumps(manifest)
        record.thumbnail_path = None
        db.commit()
        return manifest
    except HTTPException:
        db.rollback()
        raise
    except Exception as error:
        db.rollback()
        raise HTTPException(422, f"Could not update character rig: {error}") from error
    finally:
        temporary.unlink(missing_ok=True)
        db.close()


@router.patch("/characters/{character_id}")
def rename_character(character_id: str, request: CharacterRename):
    name = request.name.strip()
    if not name:
        raise HTTPException(400, "Model name cannot be empty")
    db = SessionLocal()
    record = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    if not record:
        db.close()
        raise HTTPException(404, "Character not found")
    record.name = name
    manifest = json.loads(record.manifest_json)
    manifest["name"] = name
    record.manifest_json = json.dumps(manifest)
    db.commit()
    result = {"id": record.id, "name": record.name}
    db.close()
    return result


@router.delete("/characters/{character_id}")
def delete_character(character_id: str):
    db = SessionLocal()
    record = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    if not record:
        db.close()
        raise HTTPException(404, "Character not found")
    character_dir = Path(record.file_path).parent
    animations = db.query(AnimationRecord).filter(AnimationRecord.character_id == character_id).all()
    animation_ids = [animation.id for animation in animations]
    projects = db.query(ProjectRecord).filter(ProjectRecord.character_id == character_id).all()
    for animation in animations:
        db.delete(animation)
    for project in projects:
        db.delete(project)
    db.delete(record)
    db.commit()
    db.close()
    if character_dir.is_dir():
        shutil.rmtree(character_dir)
    _remove_animation_files(animation_ids)
    return {
        "deleted": True,
        "character_id": character_id,
        "projects_deleted": len(projects),
        "animations_deleted": len(animation_ids),
    }


@router.get("/characters/{character_id}")
def get_character(character_id: str):
    db = SessionLocal()
    record = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    db.close()
    if not record:
        raise HTTPException(404, "Character not found")
    return {"id": record.id, "name": record.name, "manifest": json.loads(record.manifest_json), "file": record.file_path}


@router.post("/characters/{character_id}/thumbnail")
def save_character_thumbnail(character_id: str, request: ThumbnailUpload):
    match = re.fullmatch(r"data:image/(jpeg|png);base64,([A-Za-z0-9+/=]+)", request.data_url)
    if not match:
        raise HTTPException(400, "Thumbnail must be a JPEG or PNG data URL")
    extension, encoded = match.groups()
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, base64.binascii.Error) as error:
        raise HTTPException(400, "Thumbnail data is not valid base64") from error
    valid_jpeg = image_bytes.startswith(b"\xff\xd8\xff")
    valid_png = image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    if not image_bytes or not (valid_jpeg if extension == "jpeg" else valid_png):
        raise HTTPException(400, "Thumbnail image data does not match its format")

    db = SessionLocal()
    record = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    if not record:
        db.close()
        raise HTTPException(404, "Character not found")
    thumbnail_path = Path(record.file_path).parent / f"thumbnail.{extension}"
    thumbnail_path.write_bytes(image_bytes)
    record.thumbnail_path = str(thumbnail_path)
    db.commit()
    db.close()
    return {"thumbnail_url": f"/api/characters/{character_id}/thumbnail"}


@router.get("/characters/{character_id}/thumbnail")
def get_character_thumbnail(character_id: str):
    db = SessionLocal()
    record = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    db.close()
    if not record or not record.thumbnail_path or not Path(record.thumbnail_path).is_file():
        raise HTTPException(404, "Character thumbnail not found")
    return FileResponse(record.thumbnail_path)


@router.get("/characters/{character_id}/model.glb")
def get_character_model(character_id: str):
    db = SessionLocal()
    record = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    db.close()
    if not record:
        raise HTTPException(404, "Character not found")
    preview_path = prepare_glb_preview(Path(record.file_path))
    return FileResponse(preview_path, media_type="model/gltf-binary", filename="character.glb")


@router.get("/characters/{character_id}/{asset_path:path}")
def get_character_asset(character_id: str, asset_path: str):
    db = SessionLocal()
    record = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    db.close()
    if not record:
        raise HTTPException(404, "Character not found")
    root = Path(record.file_path).parent.resolve()
    candidate = (root / Path(asset_path)).resolve()
    if root not in candidate.parents or not candidate.is_file():
        raise HTTPException(404, "Character asset not found")
    return FileResponse(candidate)


@router.get("/projects")
def list_projects():
    db = SessionLocal()
    projects = db.query(ProjectRecord).order_by(ProjectRecord.created_at.desc()).all()
    characters = {record.id: record.name for record in db.query(CharacterRecord).all()}
    result = []
    for project in projects:
        result.append({
            "id": project.id,
            "name": project.name,
            "character_id": project.character_id,
            "character_name": characters.get(project.character_id, "Missing model"),
            "animation_count": db.query(AnimationRecord).filter(AnimationRecord.project_id == project.id).count(),
        })
    db.close()
    return {"projects": result}


@router.post("/projects")
def create_project(request: ProjectCreate):
    name = request.name.strip()
    if not name:
        raise HTTPException(400, "Project name cannot be empty")
    db = SessionLocal()
    if not db.query(CharacterRecord).filter(CharacterRecord.id == request.character_id).first():
        db.close()
        raise HTTPException(404, "Character not found")
    project = ProjectRecord(id=str(uuid.uuid4()), name=name, character_id=request.character_id)
    db.add(project)
    db.commit()
    result = {
        "id": project.id,
        "name": project.name,
        "character_id": project.character_id,
        "animation_count": 0,
    }
    db.close()
    return result


@router.patch("/projects/{project_id}")
def rename_project(project_id: str, request: ProjectRename):
    name = request.name.strip()
    if not name:
        raise HTTPException(400, "Project name cannot be empty")
    db = SessionLocal()
    project = db.query(ProjectRecord).filter(ProjectRecord.id == project_id).first()
    if not project:
        db.close()
        raise HTTPException(404, "Project not found")
    project.name = name
    db.commit()
    result = {"id": project.id, "name": project.name, "character_id": project.character_id}
    db.close()
    return result


@router.delete("/projects/{project_id}")
def delete_project(project_id: str):
    db = SessionLocal()
    project = db.query(ProjectRecord).filter(ProjectRecord.id == project_id).first()
    if not project:
        db.close()
        raise HTTPException(404, "Project not found")
    animations = db.query(AnimationRecord).filter(AnimationRecord.project_id == project_id).all()
    animation_ids = [animation.id for animation in animations]
    for animation in animations:
        db.delete(animation)
    db.delete(project)
    db.commit()
    db.close()
    _remove_animation_files(animation_ids)
    return {"deleted": True, "project_id": project_id, "animations_deleted": len(animation_ids)}


@router.get("/projects/{project_id}/animations")
def list_project_animations(project_id: str):
    db = SessionLocal()
    if not db.query(ProjectRecord).filter(ProjectRecord.id == project_id).first():
        db.close()
        raise HTTPException(404, "Project not found")
    records = (
        db.query(AnimationRecord)
        .filter(AnimationRecord.project_id == project_id)
        .order_by(AnimationRecord.created_at.desc())
        .all()
    )
    result = []
    for record in records:
        result.append({
            **json.loads(record.metadata_json),
            "id": record.id,
            "prompt": record.prompt,
            "created_at": record.created_at.isoformat(),
        })
    db.close()
    return {"animations": result}


def _build_motion(prompt, duration, fps, *, body_animation, facial_animation, hand_animation,
                  root_motion, emotion, emotion_intensity, style, seamless_loop, seed, speed,
                  datasets, use_neural_model, gen2, clip_id, bind_pose, exact_clip):
    """Run the local-model -> procedural pipeline for a single prompt window."""
    emotion = resolve_prompt_emotion(prompt, emotion)
    local_result = None
    if body_animation and not bind_pose and (datasets or use_neural_model or gen2 in ("gen4","gen5")):
        if use_neural_model and not LOCAL_MODEL_PATH.is_file():
            raise HTTPException(409, "Train the local model first.")
        try:
            local_result = generate_local_motion(
                prompt=prompt,
                datasets=datasets,
                duration=duration,
                fps=fps,
                hand_animation=hand_animation,
                root_motion=root_motion,
                model_path=LOCAL_MODEL_PATH if use_neural_model else None,
                speed=speed,
                exact_clip=exact_clip,
                gen2_path=GEN2_PATH if gen2 in ("text","guided") else None,
                gen5_path=GEN5_PATH if gen2=="gen5" else None,
                gen5_library_path=GEN5_LIBRARY_PATH if gen2=="gen5" else None,
                gen4_path=GEN4_PATH if gen2=="gen4" else None, seed=seed,
                gen3_path=GEN3_PATH if gen2=="gen3" else None,
                guided=gen2 == "guided",
                seamless_loop=seamless_loop,
            )
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
    timeline = local_result[0].get("timeline") if local_result else None
    motion = generate_procedural_motion(
        prompt=prompt,
        duration=len(local_result[0]["body_rotations"]) / fps if timeline else duration,
        fps=fps,
        emotion=emotion,
        emotion_intensity=emotion_intensity,
        style=style,
        body_animation=body_animation and local_result is None and not bind_pose,
        facial_animation=facial_animation,
        hand_animation=hand_animation,
        root_motion=root_motion,
        seamless_loop=seamless_loop,
        seed=seed,
    )
    provider, source_dataset_id = ("bind-pose" if bind_pose else "procedural"), None
    if local_result:
        local_motion, provider = local_result
        if "contact_probability" in local_motion:
            motion["contact_probability"] = local_motion["contact_probability"]
        if local_motion.get("running_cycle"):
            motion["running_cycle"] = True
        for key in ("body_rotations", "root_translation", "foot_contacts", "body_mask", "frame_mask"):
            motion[key] = local_motion[key]
        express_body(motion, emotion, emotion_intensity, style, fps, timeline,
                     loop=seamless_loop and not timeline)
        if body_animation and hand_animation:
            express_hands(motion, emotion, emotion_intensity)
        if seamless_loop and not timeline:
            for key in ("body_rotations", "root_translation"):
                if key == "root_translation" and root_motion and motion.get("running_cycle"):
                    continue
                motion[key][-1] = motion[key][0]
        source_dataset_id = local_motion["source_dataset_id"]
    return motion, provider, timeline, source_dataset_id


def _generate_single(request, datasets, facial_enabled):
    checkpoint = GEN5_PATH if request.gen2=="gen5" else GEN4_PATH if request.gen2=="gen4" else GEN3_PATH
    if request.gen2 and (request.clip_id or request.use_neural_model or not checkpoint.is_file() or (request.gen2 not in ("gen4","gen5") and not datasets)):
        raise HTTPException(409, "Select one available motion model.")
    if request.clip_id:
        datasets = [item for item in datasets if item["id"] == request.clip_id]
        if not datasets or request.prompt != datasets[0]["label"] or request.use_neural_model:
            raise HTTPException(409, "The selected clip changed. Choose it again.")
    motion, provider, timeline, source_dataset_id = _build_motion(
        prompt=request.prompt, duration=request.duration, fps=request.fps,
        body_animation=request.body_animation, facial_animation=facial_enabled,
        hand_animation=request.hand_animation,
        root_motion=request.root_motion or bool(request.path),
        emotion=request.emotion, emotion_intensity=request.emotion_intensity, style=request.style,
        seamless_loop=request.seamless_loop, seed=request.seed, speed=request.speed,
        datasets=datasets, use_neural_model=request.use_neural_model, gen2=request.gen2,
        clip_id=request.clip_id, bind_pose=request.bind_pose, exact_clip=bool(request.clip_id),
    )
    # Keep authored sample rate exact. Playback speed is a separate scalar so
    # fractional values are not quantized by rounding FPS to an integer.
    return motion, provider, timeline, source_dataset_id, request.fps


def _generate_segmented(request, datasets, facial_enabled):
    """Play a different prompt in each time window, then blend the joins."""
    segments = sorted(request.segments, key=lambda item: item.start)
    total_frames = max(1, int(round(max(item.end for item in segments) * request.fps)))
    probabilities = np.zeros((total_frames,2),np.float32)
    has_contacts = False
    pieces = []
    for segment in segments:
        frames = max(1, int(round((segment.end - segment.start) * request.fps)))
        motion, _, _, _ = _build_motion(
            prompt=segment.prompt, duration=segment.end - segment.start, fps=request.fps,
            body_animation=request.body_animation, facial_animation=facial_enabled,
            hand_animation=request.hand_animation,
            root_motion=request.root_motion or bool(request.path),
            emotion=request.emotion, emotion_intensity=request.emotion_intensity, style=request.style,
            seamless_loop=False, seed=request.seed, speed=1.0,
            datasets=datasets, use_neural_model=request.use_neural_model, gen2=request.gen2,
            clip_id=None, bind_pose=False, exact_clip=False,
        )
        if "contact_probability" in motion:
            start = round(segment.start*request.fps)
            count = min(frames,total_frames-start)
            probabilities[start:start+count] = resample(motion["contact_probability"],frames)[:count]
            has_contacts = True
        pieces.append({
            "start": int(round(segment.start * request.fps)),
            "body": resample(motion["body_rotations"], frames),
            "root": resample(motion["root_translation"], frames),
            "face": resample(motion["facial_weights"], frames),
        })
    body, root, face = compose_timeline(pieces, total_frames, request.fps)
    motion = {
        "body_rotations": body,
        "root_translation": root,
        "facial_weights": face,
        "foot_contacts": np.zeros((total_frames, 4), np.uint8),
        "body_mask": np.any(body != 0, axis=2).astype(np.uint8),
        "face_mask": np.where(face != 0, 1.0, 0.0).astype(np.uint8),
        "frame_mask": np.ones(total_frames, np.uint8),
        "canonical_joints": np.asarray(CANONICAL_JOINTS, dtype="U32"),
        "face_channels": np.asarray(FACE_CHANNELS, dtype="U32"),
    }
    timeline = {
        "actions": [segment.prompt for segment in segments],
        "segments": [
            {
                "prompt": segment.prompt,
                "emotion": resolve_prompt_emotion(segment.prompt, request.emotion),
                "start": segment.start,
                "end": segment.end,
                "start_frame": int(round(segment.start * request.fps)),
                "frames": max(1, int(round((segment.end - segment.start) * request.fps))),
            }
            for segment in segments
        ],
    }
    if has_contacts:
        motion["contact_probability"] = probabilities
    return motion, request.gen2 if request.gen2 in ("gen4","gen5") else "gen3" if has_contacts else "timeline", timeline, None, request.fps


@router.post("/animations/generate")
def generate_animation(request: GenerateRequest):
    db = SessionLocal()
    character = db.query(CharacterRecord).filter(CharacterRecord.id == request.character_id).first()
    if not character:
        db.close()
        raise HTTPException(404, "Character not found")

    if request.project_id:
        project = db.query(ProjectRecord).filter(ProjectRecord.id == request.project_id).first()
        if not project or project.character_id != character.id:
            db.close()
            raise HTTPException(400, "Project does not belong to the selected model")
    else:
        project = db.query(ProjectRecord).filter(ProjectRecord.character_id == character.id).first()
        if not project:
            project = ProjectRecord(
                id=str(uuid.uuid4()),
                name=Path(character.name).stem or character.name,
                character_id=character.id,
            )
            db.add(project)
            db.flush()

    manifest = json.loads(character.manifest_json)
    emotion_control_auto = request.emotion.strip().casefold() in {"", "neutral", "auto", "automatic"}
    emotion_inferred_from_prompt = False
    inferred_emotions = []
    if not request.bind_pose:
        if request.segments:
            if emotion_control_auto:
                segment_emotions = [resolve_prompt_emotion(segment.prompt, request.emotion) for segment in request.segments]
                inferred_emotions = list(dict.fromkeys(item for item in segment_emotions if item != "Neutral"))
            emotion_inferred_from_prompt = bool(inferred_emotions)
        else:
            resolved_emotion = resolve_prompt_emotion(request.prompt, request.emotion)
            emotion_inferred_from_prompt = emotion_control_auto and resolved_emotion != "Neutral"
            if emotion_inferred_from_prompt:
                inferred_emotions = [resolved_emotion]
            if resolved_emotion != request.emotion:
                request = request.model_copy(update={"emotion": resolved_emotion})
    facial_available = has_facial_animation_data(manifest)
    facial_enabled = request.facial_animation and facial_available
    # An explicit null selects library mode. Keep pinned clips and special modes intact.
    if ("gen2" not in request.model_fields_set and request.body_animation
            and not (request.clip_id or request.use_neural_model or request.bind_pose)
            and GEN5_PATH.is_file()):
        request = request.model_copy(update={"gen2": "gen5"})
    dataset_records = [] if request.gen2 in ("gen4","gen5") else db.query(MotionDatasetRecord).order_by(MotionDatasetRecord.created_at.asc()).all()
    datasets = _dataset_payload(dataset_records)

    try:
        if request.segments:
            motion, provider, timeline, source_dataset_id, playback_fps = _generate_segmented(
                request, datasets, facial_enabled)
        else:
            motion, provider, timeline, source_dataset_id, playback_fps = _generate_single(
                request, datasets, facial_enabled)
    except HTTPException:
        db.close()
        raise
    except (ValueError, KeyError, OSError) as exc:
        db.close()
        raise HTTPException(422, str(exc)) from exc

    path_meta = None
    if request.path:
        applied = apply_motion_path(
            motion["body_rotations"], motion["root_translation"],
            [[point.x, point.z] for point in request.path],
            request.path_closed, fps=request.fps, flip=request.path_flip,
        )
        if applied:
            path_meta = {
                "points": [[point.x, point.z] for point in request.path],
                "closed": request.path_closed,
            }

    animation_id = str(uuid.uuid4())
    frame_count = motion["body_rotations"].shape[0]
    motion["fps"] = np.asarray(playback_fps, dtype=np.int32)
    playback_speed = timeline.get("playback_speed",1.) if timeline else request.speed
    prompts = [segment.prompt for segment in request.segments] if request.segments else [request.prompt]
    metadata = {
        "id": animation_id,
        "character_id": request.character_id,
        "project_id": project.id,
        "captions": [" · ".join(prompts)],
        "emotion": request.emotion,
        "emotion_inferred_from_prompt": emotion_inferred_from_prompt,
        "inferred_emotions": inferred_emotions,
        "emotion_intensity": request.emotion_intensity,
        "style": request.style,
        "duration": frame_count / playback_fps / playback_speed,
        "requested_duration": request.duration,
        "fps": playback_fps,
        "speed": playback_speed,
        "timeline": timeline,
        "seed": request.seed,
        "frame_count": frame_count,
        "provider": provider,
        "provider_status": "implemented",
        "source_dataset_id": source_dataset_id,
        "seamless_loop": request.seamless_loop and not timeline,
        "root_motion": request.root_motion or bool(request.path),
        "skeleton_version": "motionforge-humanoid-v1",
        "facial_version": "arkit-compatible-v1",
        "available_channels": {
            "body": request.body_animation,
            "facial": facial_enabled,
            "hands": request.hand_animation,
        },
        "warnings": [
            "انیمیشن صورت انجام نشد؛ برای این مدل Blend Shape یا استخوان‌های صورت پیدا نشد. انیمیشن بدن همچنان فعال است."
        ] if request.facial_animation and not facial_available else [],
        "created_at": datetime.utcnow().isoformat(),
    }
    if path_meta:
        metadata["path"] = path_meta
    if metadata["provider"] == "gen3":
        metadata["dataset_signature"] = dataset_signature(datasets)
    return _save_motion(db, character, motion, metadata, request.constraints and request.body_animation)


@router.get("/rig/limits")
def rig_limits():
    return BOUNDS


@lru_cache(maxsize=1)
def _face_landmarker():
    with _FACE_LANDMARKER_LOCK:
        return _create_face_landmarker()


def _create_face_landmarker():
    try:
        if not FACE_LANDMARKER_MODEL.is_file():
            FACE_LANDMARKER_MODEL.parent.mkdir(parents=True, exist_ok=True)
            temporary = FACE_LANDMARKER_MODEL.with_suffix(FACE_LANDMARKER_MODEL.suffix + ".download")
            try:
                with urlopen(_FACE_LANDMARKER_URL, timeout=45) as response:
                    model_bytes = response.read(16 * 1024 * 1024 + 1)
                if len(model_bytes) > 16 * 1024 * 1024 or hashlib.sha256(model_bytes).hexdigest() != _FACE_LANDMARKER_SHA256:
                    raise ValueError("Downloaded face landmark model failed its size or SHA-256 check")
                temporary.write_bytes(model_bytes)
                temporary.replace(FACE_LANDMARKER_MODEL)
            finally:
                temporary.unlink(missing_ok=True)
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        return mp, vision.FaceLandmarker.create_from_options(options)
    except Exception as error:
        raise HTTPException(503, f"Could not load the face landmark model: {error}") from error


def _detect_face_landmarks(image_bytes: bytes):
    if not image_bytes or len(image_bytes) > 16 * 1024 * 1024:
        raise HTTPException(413, "Face scan image must be between 1 byte and 16 MB")
    try:
        import cv2

        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unsupported or corrupt image")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp, landmarker = _face_landmarker()
        with _FACE_LANDMARKER_LOCK:
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(422, f"Could not scan this face image: {error}") from error
    if not result.face_landmarks:
        return {"landmarks": [], "blendshapes": {}, "confidence": 0.0, "message": "No face was detected"}
    face = result.face_landmarks[0]
    blendshapes = {}
    if result.face_blendshapes:
        blendshapes = {item.category_name: float(item.score) for item in result.face_blendshapes[0]}
    return {
        "landmarks": [[float(point.x), float(point.y), float(point.z)] for point in face],
        "blendshapes": blendshapes,
        "confidence": 1.0,
    }


@router.post("/rig/face-landmarks")
async def scan_face_landmarks(file: UploadFile = File(...)):
    """Detect facial landmarks in a rendered front view of a character mesh."""
    payload = await file.read(16 * 1024 * 1024 + 1)
    return await run_in_threadpool(_detect_face_landmarks, payload)


@router.post("/animations/{animation_id}/pose")
def edit_pose(animation_id: str, edit: PoseEdit):
    with SessionLocal() as db:
        original = db.get(AnimationRecord, animation_id)
        if not original:
            raise HTTPException(404, "Animation not found")
        character = db.get(CharacterRecord, original.character_id)
        if not character:
            raise HTTPException(404, "Character not found")
        metadata = json.loads(original.metadata_json)
        with np.load(original.npz_path, allow_pickle=False) as data:
            motion = dict(data)
        try:
            apply_keys(motion, edit.keys)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        metadata.update(id=str(uuid.uuid4()), parent_id=animation_id, provider="pose-editor",
                        created_at=datetime.utcnow().isoformat(), seamless_loop=False,
                        captions=["Pose · " + original.prompt.removeprefix("Pose · ")])
        metadata["available_channels"]["body"] = True
        return _save_motion(db, character, motion, metadata, edit.constraints)


def _save_motion(db, character, motion, metadata, constraints):
    animation_id = metadata["id"]
    metadata["contacts"] = constrain(motion, Path(character.file_path), metadata["fps"],
        preserve_trajectory=metadata.get("root_motion", False)) if constraints else None
    plan = metadata.get("timeline") or {}
    if plan.get("interaction") == "fridge" and not metadata.get("path") and not metadata.get("parent_id"):
        from animation.fridge import bake
        metadata["fridge"] = bake(motion, Path(character.file_path), plan["starts"])
    if metadata["provider"] == "gen3":
        if not metadata.get("parent_id") and not metadata.get("path"):
            from backend.services.gen3 import load, learned_pose
            model = load(GEN3_PATH,GEN3_PATH.stat().st_mtime_ns,metadata["dataset_signature"])
            if hasattr(model,"pose_head"):
                learned_pose(model,motion,plan,metadata["fps"],Path(character.file_path))
            else:
                from backend.services.gen3_pose import articulate
                articulate(motion, Path(character.file_path), plan, metadata["fps"])
        if not metadata.get("path") and (plan.get("seated_tv") or "Watching TV" in plan.get("actions",[])):
            from animation.lounge import bake
            metadata["lounge"] = bake(motion,Path(character.file_path),plan)
        motion["body_mask"] = np.any(motion["body_rotations"] != 0,axis=2).astype(np.uint8)
        from backend.services.gen3 import quality
        metadata["quality"] = quality(motion["body_rotations"],motion["root_translation"],
                                      metadata["fps"]*metadata["speed"])
    animation_dir = DATA_DIR / "animations" / animation_id
    animation_dir.mkdir(parents=True, exist_ok=True)
    npz_path = animation_dir / f"{animation_id}.npz"
    np.savez_compressed(npz_path, **motion)
    (animation_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    db.add(AnimationRecord(
        id=animation_id,
        character_id=metadata["character_id"],
        project_id=metadata["project_id"],
        prompt=metadata["captions"][0],
        metadata_json=json.dumps(metadata),
        npz_path=str(npz_path),
    ))
    db.commit()
    db.close()

    preview = {
        "body_rotations": motion["body_rotations"].tolist(),
        "root_translation": motion["root_translation"].tolist(),
        "facial_weights": motion["facial_weights"].tolist(),
        "canonical_joints": motion["canonical_joints"].tolist(),
        "face_channels": motion["face_channels"].tolist(),
    }
    preview.update(metadata)
    preview["npz_path"] = str(npz_path)
    return preview


@router.get("/animations/{animation_id}")
def get_animation(animation_id: str):
    db = SessionLocal()
    record = db.query(AnimationRecord).filter(AnimationRecord.id == animation_id).first()
    db.close()
    if not record:
        raise HTTPException(404, "Animation not found")
    motion = np.load(record.npz_path)
    metadata = json.loads(record.metadata_json)
    return {
        **metadata,
        "body_rotations": motion["body_rotations"].tolist(),
        "root_translation": motion["root_translation"].tolist(),
        "facial_weights": motion["facial_weights"].tolist(),
        "canonical_joints": motion["canonical_joints"].tolist(),
        "face_channels": motion["face_channels"].tolist(),
    }


@router.delete("/animations/{animation_id}")
def delete_animation(animation_id: str):
    db = SessionLocal()
    record = db.query(AnimationRecord).filter(AnimationRecord.id == animation_id).first()
    if not record:
        db.close()
        raise HTTPException(404, "Animation not found")
    deleted_id = record.id
    project_id = record.project_id
    db.delete(record)
    db.commit()
    db.close()
    _remove_animation_files([deleted_id])
    return {"deleted": True, "animation_id": deleted_id, "project_id": project_id}


@router.post("/animations/{animation_id}/fbx")
def export_fbx(animation_id: str, animation: UploadFile = File(...)):
    with SessionLocal() as db:
        record = db.get(AnimationRecord, animation_id)
        if not record:
            raise HTTPException(404, "Animation not found")
        metadata = json.loads(record.metadata_json)
    executable = find_blender()
    if not executable:
        raise HTTPException(503, "Install Blender to export FBX.")
    try:
        binary = convert_animated_glb(executable, animation.file, int(metadata["fps"]),
                                      int(metadata["frame_count"]))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Blender took too long to export the FBX.") from exc
    except (RuntimeError, OSError) as exc:
        logging.getLogger(__name__).exception("FBX export failed")
        raise HTTPException(500, "Blender could not convert the animation. See server logs.") from exc
    return Response(binary, media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="animation.fbx"'})


@router.post("/exports/blend")
def export_blend(character_id: str, animation_id: str):
    db = SessionLocal()
    character = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    animation = db.query(AnimationRecord).filter(AnimationRecord.id == animation_id).first()
    db.close()
    if not character or not animation:
        raise HTTPException(404, "Character or animation not found")

    status = blender_export_status()
    export_dir = DATA_DIR / "exports" / animation_id
    export_dir.mkdir(parents=True, exist_ok=True)
    script = write_blender_script(export_dir, Path(character.file_path), Path(animation.npz_path), export_dir / "animation.blend")
    if not status["available"]:
        return {
            "available": False,
            "status": "blender_unavailable",
            "message": "Blender was not found. Install Blender and set BLENDER_EXECUTABLE.",
            "script": str(script),
        }
    result = subprocess.run(
        [status["executable"], "--background", "--python", str(script), "--",
         "--input", character.file_path, "--motion", animation.npz_path, "--output", str(export_dir / "animation.blend")],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not (export_dir / "animation.blend").exists():
        raise HTTPException(500, f"Blender export failed: {result.stderr[-4000:]}")
    return {"available": True, "status": "exported", "file": str(export_dir / "animation.blend")}


@router.post("/exports/glb")
def export_glb(character_id: str, animation_id: str):
    db = SessionLocal()
    character = db.query(CharacterRecord).filter(CharacterRecord.id == character_id).first()
    animation = db.query(AnimationRecord).filter(AnimationRecord.id == animation_id).first()
    db.close()
    if not character or not animation:
        raise HTTPException(404, "Character or animation not found")

    export_dir = DATA_DIR / "exports" / animation_id
    export_dir.mkdir(parents=True, exist_ok=True)
    exported = export_dir / "animation.glb"
    shutil.copy2(character.file_path, exported)
    (export_dir / "animation.motion.npz").write_bytes(Path(animation.npz_path).read_bytes())
    shutil.copy2(DATA_DIR / "animations" / animation_id / "metadata.json", export_dir / "metadata.json")
    return {
        "available": True,
        "status": "exported",
        "file": str(exported),
        "motion_file": str(export_dir / "animation.motion.npz"),
        "metadata_file": str(export_dir / "metadata.json"),
        "note": "Character geometry is preserved. Canonical motion is bundled alongside the source GLB until native channel baking is available.",
    }


@router.get("/exports/download")
def download_export(file: str):
    path = Path(file)
    if not path.exists():
        raise HTTPException(404, "Export not found")
    return FileResponse(path, filename=path.name)


@router.get("/system/hardware")
def hardware():
    import platform
    import sys

    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "gpu": "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
        "gpu_vram_mib": 6144,
        "blender": blender_export_status(),
    }


@router.get("/system/health")
def health():
    training = local_training_status()
    return {
        "status": "ok",
        "procedural_provider": "implemented",
        "neural_provider": training["provider"] if training["model_ready"] else "not-trained",
        "local_dataset_count": training["dataset_count"],
    }
