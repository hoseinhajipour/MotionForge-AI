"""Fit a compact Gen 5 motion-field adapter from the canonical local library."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn
from torch.nn import functional as F

from backend.api.routes import GEN5_LIBRARY_PATH
from backend.services.local_motion_model import _read_clip, dataset_signature
from motionforge.gen5 import LIBRARY_SCHEMA, library_phase_features
from tools.audit_model import records


class MotionField(nn.Module):
    def __init__(self, clips: int):
        super().__init__()
        self.embedding = nn.Embedding(clips, 32)
        self.fc1 = nn.Linear(49, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 168)

    def forward(self, clip_ids, phase):
        x = torch.cat((self.embedding(clip_ids), phase), dim=-1)
        x = F.silu(self.fc1(x))
        x = F.silu(self.fc2(x))
        return self.fc3(x)


def _is_cyclic(label: str, body: np.ndarray) -> bool:
    words = set(label.casefold().replace("_", " ").replace("-", " ").split())
    if words.intersection({"walk", "walking", "run", "running", "jog", "dance", "dancing", "idle", "loop", "cycle"}):
        return True
    difference = (body[-1] - body[0] + np.pi) % (2 * np.pi) - np.pi
    core = difference[[1, 2, 3, 4, 5, 6, 9, 10, 11, 28, 29, 30, 45, 46, 47, 49, 50, 51]]
    return float(np.mean(np.abs(core))) < 0.16 and float(np.percentile(np.abs(core), 95)) < 0.45


def _prepare(data):
    clips = []
    skipped = []
    for item in data:
        try:
            body, root = _read_clip(item["motion_path"], 64)
            if len(body) < 8 or not np.isfinite(body).all() or not np.isfinite(root).all():
                raise ValueError("too few frames or non-finite motion")
            body = np.unwrap(body, axis=0)
            body -= 2 * np.pi * np.round(body.mean(axis=0, keepdims=True) / (2 * np.pi))
            cyclic = _is_cyclic(item["label"], body)
            body = gaussian_filter1d(body, 0.62, axis=0, mode="wrap" if cyclic else "nearest")
            if np.percentile(np.abs(np.diff(body, axis=0)), 99.9) > 2.8:
                raise ValueError("high-frequency joint spikes")
            if np.max(np.abs(root)) > 75:
                raise ValueError("root translation exceeds the 75 m safety limit")
            travel = root[-1] - root[0] if cyclic else np.zeros(3, np.float32)
            root = root - root[0] - np.linspace(0, 1, len(root), dtype=np.float32)[:, None] * travel
            if cyclic:
                body[-1] = body[0]
                root[-1] = root[0]
            target = np.column_stack((body.reshape(len(body), -1), root)).astype(np.float32)
            duration = max((item["frame_count"] - 1) / max(float(item.get("source_fps") or 30), 1), 1 / 120)
            source_fps = max(float(item.get("source_fps") or 30), 1)
            clips.append({
                "id": item["id"],
                "label": item["label"],
                "description": item.get("description", ""),
                "source_name": item["source_name"],
                "duration": duration,
                "source_fps": source_fps,
                "cyclic": cyclic,
                "travel": travel.astype(np.float32),
                "target": target,
            })
        except Exception as error:  # noqa: BLE001 - individual bad takes must not stop a folder retrain.
            skipped.append({"label": item.get("label", ""), "error": str(error)[:160]})
    if not clips:
        raise ValueError("No usable motion clips passed the import and noise checks.")
    return clips, skipped


def train(data, signature: str, epochs: int = 100):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"Training on GPU: {torch.cuda.get_device_name()}", flush=True)
    else:
        print("Training on CPU (CUDA unavailable)", flush=True)
    torch.manual_seed(2027)
    torch.set_num_threads(3)

    clips, skipped = _prepare(data)
    count = len(clips)
    phases = np.linspace(0, 1, 64, dtype=np.float32)
    phase_rows = np.stack([library_phase_features(phases, item["cyclic"]) for item in clips])
    targets = np.stack([item["target"] for item in clips]).astype(np.float32)
    train_mask = np.arange(64) % 8 != 0
    validation_mask = ~train_mask
    train_values = targets[:, train_mask].reshape(-1, 168)
    mu = train_values.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = train_values.std(axis=0).astype(np.float32)
    sd[sd < 0.04] = 0.04
    normalized = (targets - mu) / sd

    ids = torch.arange(count, dtype=torch.long, device=device)
    phase_tensor = torch.tensor(phase_rows, dtype=torch.float32, device=device)
    target_tensor = torch.tensor(normalized, dtype=torch.float32, device=device)
    train_mask_t = torch.tensor(train_mask, dtype=torch.bool, device=device)
    validation_mask_t = torch.tensor(validation_mask, dtype=torch.bool, device=device)
    model = MotionField(count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0005)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    batch_size = 64

    def evaluate():
        model.eval()
        normalized_errors = []
        raw_errors = []
        with torch.no_grad():
            for start in range(0, count, batch_size):
                batch_ids = ids[start:start + batch_size]
                pred = model(batch_ids[:, None].expand(-1, 64), phase_tensor[start:start + batch_size])
                target = target_tensor[start:start + batch_size]
                normalized_errors.append((pred[:, validation_mask_t] - target[:, validation_mask_t]).abs().mean().item())
                pred_raw = pred[:, validation_mask_t] * torch.tensor(sd, device=device) + torch.tensor(mu, device=device)
                target_raw = target[:, validation_mask_t] * torch.tensor(sd, device=device) + torch.tensor(mu, device=device)
                delta = pred_raw - target_raw
                angular = torch.remainder(delta[..., :165] + np.pi, 2 * np.pi) - np.pi
                root_error = torch.linalg.vector_norm(delta[..., 165:], dim=-1)
                raw_errors.append((angular.abs().mean().item(), root_error.mean().item()))
        return float(np.mean(normalized_errors)), np.mean(np.asarray(raw_errors), axis=0)

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(count, device=device)
        for batch_ids in order.split(batch_size):
            phase = phase_tensor[batch_ids]
            target = target_tensor[batch_ids]
            clip_ids = batch_ids[:, None].expand(-1, 64)
            prediction = model(clip_ids, phase)
            data_loss = F.smooth_l1_loss(prediction[:, train_mask_t], target[:, train_mask_t])
            pred_delta = prediction[:, 1:] - prediction[:, :-1]
            target_delta = target[:, 1:] - target[:, :-1]
            pair_mask = train_mask_t[1:] & train_mask_t[:-1]
            motion_loss = F.smooth_l1_loss(pred_delta[:, pair_mask], target_delta[:, pair_mask])
            optimizer.zero_grad(set_to_none=True)
            (data_loss + 0.035 * motion_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        score, raw = evaluate()
        if not np.isfinite(score) or not np.isfinite(raw).all():
            raise ValueError("Gen 5 validation produced a non-finite score.")
        if score < best_loss:
            best_loss = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch in (35, 65):
            for group in optimizer.param_groups:
                group["lr"] *= 0.35
        print(f"{10 + 80 * (epoch + 1) / epochs:.1f}% Gen 5 library epoch {epoch + 1}/{epochs} validation {score:.5f}", flush=True)
        if stale_epochs >= 18:
            break

    if best_state is None:
        raise ValueError("Gen 5 did not produce a validated checkpoint.")
    model.load_state_dict(best_state)
    validation_errors = []
    per_clip_angles = []
    per_clip_roots = []
    with torch.no_grad():
        for start in range(0, count, batch_size):
            batch_ids = ids[start:start + batch_size]
            prediction = model(batch_ids[:, None].expand(-1, 64), phase_tensor[start:start + batch_size])
            target = target_tensor[start:start + batch_size]
            pred_raw = prediction[:, validation_mask_t] * torch.tensor(sd, device=device) + torch.tensor(mu, device=device)
            target_raw = target[:, validation_mask_t] * torch.tensor(sd, device=device) + torch.tensor(mu, device=device)
            delta = pred_raw - target_raw
            angular = torch.remainder(delta[..., :165] + np.pi, 2 * np.pi) - np.pi
            root_error = torch.linalg.vector_norm(delta[..., 165:], dim=-1)
            validation_errors.append((angular.abs().mean().item(), root_error.mean().item()))
            per_clip_angles.extend(angular.abs().mean(dim=(1, 2)).cpu().numpy().tolist())
            per_clip_roots.extend(root_error.mean(dim=1).cpu().numpy().tolist())
    angle_mae, root_mae = np.mean(np.asarray(validation_errors), axis=0).tolist()
    if angle_mae > 1.0 or root_mae > 2.0:
        raise ValueError(
            f"Quality gate rejected the candidate (pose MAE {angle_mae:.3f} rad, root MAE {root_mae:.3f} m). "
            "The previous Gen 5 library remains active."
        )

    clip_angles = np.asarray(per_clip_angles)
    clip_roots = np.asarray(per_clip_roots)
    keep = (clip_angles <= 0.8) & (clip_roots <= 1.5)
    if not keep.any():
        raise ValueError("The Gen 5 quality gate rejected every motion clip; the previous library remains active.")
    quality_skipped = [
        {"label": clips[index]["label"], "error": f"validation error {clip_angles[index]:.2f} rad"}
        for index in np.flatnonzero(~keep)
    ]
    skipped.extend(quality_skipped)
    angle_mae = float(clip_angles[keep].mean())
    root_mae = float(clip_roots[keep].mean())
    kept_clips = [item for index, item in enumerate(clips) if keep[index]]

    state = best_state
    payload = {
        "embedding": state["embedding.weight"].numpy()[keep].astype(np.float16),
        **{key: value.numpy().astype(np.float16) for key, value in state.items() if key != "embedding.weight"},
        "mu": mu,
        "sd": sd,
        "labels": np.asarray([item["label"] for item in kept_clips], dtype="U160"),
        "descriptions": np.asarray([item["description"] for item in kept_clips], dtype="U1200"),
        "search_texts": np.asarray([
            " ".join((item["label"], item["description"], item["source_name"]))
            for item in kept_clips
        ], dtype="U2048"),
        "source_names": np.asarray([item["source_name"] for item in kept_clips], dtype="U512"),
        "dataset_ids": np.asarray([item["id"] for item in kept_clips], dtype="U64"),
        "durations": np.asarray([item["duration"] for item in kept_clips], dtype=np.float32),
        "source_fps": np.asarray([item["source_fps"] for item in kept_clips], dtype=np.float32),
        "cyclic": np.asarray([item["cyclic"] for item in kept_clips], dtype=np.uint8),
        "travel": np.stack([item["travel"] for item in kept_clips]).astype(np.float32),
        "schema": LIBRARY_SCHEMA,
        "signature": signature,
        "device": device,
        "frames": len(kept_clips) * 64,
        "epochs": best_epoch,
        "angle_mae": angle_mae,
        "root_mae": root_mae,
        "skipped_count": len(skipped),
        "skipped_examples": json.dumps(skipped[:25], ensure_ascii=False),
    }
    GEN5_LIBRARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=GEN5_LIBRARY_PATH.parent) as temp:
        candidate = Path(temp) / "gen5_library.npz"
        np.savez_compressed(candidate, **payload)
        # Re-open before swapping so a partial/corrupt candidate never replaces a usable model.
        with np.load(candidate, allow_pickle=False) as archive:
            if str(archive["schema"]) != LIBRARY_SCHEMA or not np.isfinite(archive["fc3.weight"]).all():
                raise ValueError("Gen 5 candidate failed its checkpoint integrity check.")
        candidate.replace(GEN5_LIBRARY_PATH)
    print(f"100% Gen 5 library ready · {len(kept_clips)} clips · filtered {len(skipped)} · {device} · {best_epoch} epochs · pose MAE {angle_mae:.3f} rad", flush=True)
    return {"clips": len(kept_clips), "skipped": len(skipped), "device": device,
            "epochs": best_epoch, "angle_mae": angle_mae, "root_mae": root_mae}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--signature")
    args = parser.parse_args()
    data = records()
    signature = dataset_signature(data)
    if args.signature and signature != args.signature:
        raise ValueError("Dataset changed before Gen 5 training started.")
    train(data, signature)
