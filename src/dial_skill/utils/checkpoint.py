"""Atomic JSONL checkpoint writer, resilient --resume loader, and run metadata logger."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Hashable, Sequence

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class JsonlCheckpointWriter:
    """Append-only JSONL writer enforcing append + flush + os.fsync per record (Invariant #6)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: BaseModel | dict[str, Any]) -> None:
        if isinstance(record, BaseModel):
            line = record.model_dump_json()
        else:
            line = json.dumps(record, ensure_ascii=False, default=str)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())


def load_jsonl(path: str | Path, ignore_corrupt_tail: bool = True) -> list[dict[str, Any]]:
    """Read JSONL records safely, optionally tolerating a partial final line from Colab disconnects."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    records: list[dict[str, Any]] = []
    lines = file_path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            is_last = idx == len(lines) - 1
            if ignore_corrupt_tail and is_last:
                logger.warning("Ignoring truncated trailing JSONL line in %s: %s", file_path, exc)
                break
            raise
    return records


def load_completed_ids(path: str | Path, id_field: str = "sample_id") -> set[str]:
    """Return set of already-completed IDs in a checkpoint JSONL file for idempotent --resume."""
    completed: set[str] = set()
    for row in load_jsonl(path, ignore_corrupt_tail=True):
        val = row.get(id_field)
        if val is not None:
            completed.add(str(val))
    return completed


def get_git_revision(cwd: str | Path | None = None) -> str:
    """Return current git HEAD SHA or 'uncommitted' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def save_run_metadata(
    run_dir: str | Path,
    config_payload: dict[str, Any],
    filename: str = "run_config.json",
) -> Path:
    """Persist run_config.json alongside git commit SHA and UTC timestamp."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": get_git_revision(),
        "config": config_payload,
    }
    out_path = out_dir / filename
    tmp_path = out_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    return out_path


def stamp_provenance(
    record: dict[str, Any],
    *,
    api_mode: str,
    api_source: str,
    requested_model: str,
    actual_model: str,
    judge_model: str | None = None,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Attach explicit official-vs-relay provenance metadata so provisional relay runs can be audited and replaced."""
    out = dict(record)
    is_relay = api_mode.lower() != "official"
    out["api_mode"] = api_mode
    out["api_source"] = api_source
    out["provisional_relay"] = is_relay
    out["requested_model"] = requested_model
    out["actual_model"] = actual_model
    if judge_model is not None:
        out["actual_judge_model"] = judge_model
    if run_tag is not None:
        out["run_tag"] = run_tag
    out["recorded_utc"] = datetime.now(timezone.utc).isoformat()
    return out


def load_layered_jsonl(
    layers: Sequence[tuple[str, str | Path]],
    key_fn: Callable[[dict[str, Any]], Hashable],
) -> tuple[dict[Hashable, dict[str, Any]], dict[str, dict[Hashable, dict[str, Any]]], dict[Hashable, str]]:
    """Load priority-ordered JSONL layers where LATER layers override EARLIER layers for the same key.

    Example (NB12 official replacement):
      layers = [("relay_provisional", RELAY_PATH), ("official", OFFICIAL_PATH)]
      -> Official always wins over relay; relay fills gaps while official credits are exhausted.
      -> Re-running in official mode checks `layer_records["official"]`, runs ONLY missing/relay-only items,
         writes to OFFICIAL_PATH, and automatically supersedes relay rows in the merged view!

    Example (NB11 post-fix refresh with official replacement):
      layers = [
          ("official_pre_fix", LEGACY_PATH),
          ("relay_post_fix", POSTFIX_RELAY_PATH),
          ("official_post_fix", POSTFIX_OFFICIAL_PATH),
      ]
      -> Untouched baselines come from `official_pre_fix`; post-fix relay overrides pre-fix DIAL_Collab;
         post-fix official automatically overrides post-fix relay once official credits refresh!
    """
    merged: dict[Hashable, dict[str, Any]] = {}
    per_layer: dict[str, dict[Hashable, dict[str, Any]]] = {}
    source_by_key: dict[Hashable, str] = {}

    for layer_name, path in layers:
        layer_idx: dict[Hashable, dict[str, Any]] = {}
        for row in load_jsonl(path, ignore_corrupt_tail=True):
            key = key_fn(row)
            layer_idx[key] = row
            merged[key] = row
            source_by_key[key] = layer_name
        per_layer[layer_name] = layer_idx

    return merged, per_layer, source_by_key


def summarize_layer_provenance(source_by_key: dict[Hashable, str]) -> dict[str, int]:
    """Count how many active merged records come from each provenance layer."""
    counts = Counter(source_by_key.values())
    return {k: int(counts[k]) for k in sorted(counts)}


def archive_superseded_relay_files(
    relay_paths: Sequence[str | Path],
    archive_dir: str | Path,
) -> list[Path]:
    """Non-destructively move superseded provisional relay files into an archive folder once replaced by official runs."""
    archived: list[Path] = []
    dest_dir = Path(archive_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for raw_p in relay_paths:
        src = Path(raw_p)
        if not src.is_file():
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        dst = dest_dir / f"{src.stem}__{stamp}{src.suffix}"
        shutil.move(str(src), str(dst))
        archived.append(dst)
    return archived


def canonicalize_record_model_id(record: dict[str, Any]) -> dict[str, Any]:
    """Normalize a saved episode/judgment dict so `model_id` reflects its truthful `actual_model` (for zero-cost reuse).

    For example, a previously saved provisional relay record with `model_id="gpt-4.1+gpt-4.1"` and
    `actual_model="gpt-5.4"` is cleanly normalized to `model_id="gpt-5.4+gpt-5.4"` so it can be reused
    directly under the native GPT-5 suite without re-running API calls.
    """
    out = dict(record)
    actual = str(out.get("actual_model") or "").strip()
    raw_mid = str(out.get("model_id") or "").strip()
    if actual and raw_mid:
        if "+" in raw_mid:
            parts = raw_mid.split("+")
            if parts[0] != actual:
                out["model_id"] = "+".join([actual] * len(parts))
        elif raw_mid != actual:
            out["model_id"] = actual
    return out


def has_expected_primary_judge(judgment_record: dict[str, Any], expected_primary_judge: str) -> bool:
    """Return True if a cached judgment was graded deterministically (silence) or with `expected_primary_judge`."""
    jm = str(judgment_record.get("actual_judge_model") or judgment_record.get("judge_model") or "")
    if jm.startswith("deterministic_silence"):
        return True
    return expected_primary_judge in jm
