"""Review library clip names and descriptions without changing motion data.

Run without arguments for a preview. Pass --apply to back up and enrich the
local SQLite catalog, and refresh motion-library search metadata if present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from motionforge.catalog_text import curate_catalog


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("MOTIONFORGE_DATA_DIR", ROOT / "storage")).resolve()
DB_PATH = DATA_DIR / "motionforge.db"
LIBRARY_PATH = DATA_DIR / "local_model" / "gen5_library.npz"


def _signature(records: list[dict]) -> str:
    ordered = sorted((
        str(row["id"]), _iso(row["created_at"]), str(row["label"]),
        str(row.get("description", "")), str(row.get("source_name", "")),
    ) for row in records)
    return hashlib.sha256(repr(ordered).encode("utf-8")).hexdigest()


def _iso(value) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    text = str(value)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return text


def _load_rows(connection: sqlite3.Connection) -> list[dict]:
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "SELECT id, source_name, label, description, file_path, motion_path, frame_count, source_fps, created_at "
        "FROM motion_datasets ORDER BY created_at ASC, id ASC"
    ).fetchall()
    return [dict(row) for row in rows]


def _refresh_library_metadata(records: list[dict], backup_dir: Path) -> int:
    if not LIBRARY_PATH.is_file():
        print("Gen 5 library adapter: not installed; it will receive this metadata when trained.")
        return 0
    with np.load(LIBRARY_PATH, allow_pickle=False) as archive:
        payload = {key: archive[key].copy() for key in archive.files}
    by_id = {str(row["id"]): row for row in records}
    ids = payload.get("dataset_ids", np.asarray([], dtype="U64")).astype(str).tolist()
    updated = 0
    labels = []
    descriptions = []
    search_texts = []
    sources = []
    for index, dataset_id in enumerate(ids):
        row = by_id.get(dataset_id)
        if row is None:
            old_label = str(payload["labels"][index])
            old_source = str(payload["source_names"][index])
            old_description = str(payload.get("descriptions", np.asarray([""] * len(ids)))[index])
            label, description, source = old_label, old_description, old_source
        else:
            label, description, source = row["label"], row["description"], row["source_name"]
            updated += 1
        labels.append(str(label))
        descriptions.append(str(description))
        sources.append(str(source))
        search_texts.append(" ".join((str(label), str(description), str(source))))
    payload["labels"] = np.asarray(labels, dtype="U256")
    payload["descriptions"] = np.asarray(descriptions, dtype="U1200")
    payload["source_names"] = np.asarray(sources, dtype="U512")
    payload["search_texts"] = np.asarray(search_texts, dtype="U2048")
    payload["signature"] = np.asarray(_signature(records))

    backup_path = backup_dir / f"gen5_library-before-catalog-enrichment-{datetime.now():%Y%m%d-%H%M%S}.npz"
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path.write_bytes(LIBRARY_PATH.read_bytes())
    with tempfile.NamedTemporaryFile(dir=LIBRARY_PATH.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **payload)
        with np.load(temporary, allow_pickle=False) as check:
            if len(check["labels"]) != len(ids) or not np.isfinite(check["fc3.weight"]).all():
                raise ValueError("Gen 5 metadata refresh failed checkpoint integrity checks.")
        temporary.replace(LIBRARY_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Gen 5 library adapter: refreshed metadata for {updated} trained clips.")
    print(f"Gen 5 adapter backup: {backup_path}")
    return updated


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Back up and write the enriched metadata.")
    args = parser.parse_args()
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Motion library database not found: {DB_PATH}")

    with sqlite3.connect(DB_PATH) as connection:
        original = _load_rows(connection)
        curated = curate_catalog(original)
        count = len(curated)
        changed_names = sum(old["label"] != new["label"] for old, new in zip(original, curated))
        filled = sum(not (old.get("description") or "").strip() for old in original)
        duplicate_names = len(curated) - len({row["label"].casefold() for row in curated})
        print(f"Reviewed {count} motion clips.")
        print(f"Names to update: {changed_names}; blank descriptions to fill: {filled}; remaining duplicate names: {duplicate_names}.")
        print("Preview:")
        for old, new in list(zip(original, curated))[:12]:
            print(f"- {old['label']} -> {new['label']}")
            print(f"  {new['description'][:320]}")
        if duplicate_names:
            raise ValueError("Curated names must be unique before applying the catalog update.")
        if not args.apply:
            print("Preview only. Re-run with --apply to back up and write the changes.")
            return

        backup_dir = DATA_DIR / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / f"motionforge-before-catalog-enrichment-{datetime.now():%Y%m%d-%H%M%S}.db"
        with sqlite3.connect(DB_PATH) as source, sqlite3.connect(backup_path) as backup:
            source.backup(backup)
        print(f"Database backup: {backup_path}")

        with connection:
            connection.executemany(
                "UPDATE motion_datasets SET label = ?, description = ? WHERE id = ?",
                [(row["label"], row["description"], row["id"]) for row in curated],
            )
        refreshed = _load_rows(connection)
        if len(refreshed) != count or any(not (row.get("description") or "").strip() for row in refreshed):
            raise ValueError("The catalog update did not persist every clip description.")
        if len({row["label"].casefold() for row in refreshed}) != count:
            raise ValueError("The catalog update did not persist unique motion names.")
        _refresh_library_metadata(refreshed, backup_dir)
        print(f"Catalog updated: {count} clips; {filled} previously blank descriptions filled.")


if __name__ == "__main__":
    main()

