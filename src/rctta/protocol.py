"""Shared protocol helpers for locked development and held-out evaluation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .provenance import canonical_hash, file_sha256


def manifest_hash(payload: dict[str, Any]) -> str:
    """Hash a JSON manifest without its self-hash field."""

    body = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def load_manifest(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("manifest_sha256") != manifest_hash(payload):
        raise ValueError(f"Manifest hash mismatch: {source}")
    return payload


def verify_pet_split_manifest(
    path: str | Path, *, source_count: int, target_count: int, source_labels_sha256: str, target_labels_sha256: str
) -> dict[str, Any]:
    payload = load_manifest(path)
    if payload.get("dataset") != "oxford_iiit_pet":
        raise ValueError(f"Oxford split manifest has the wrong dataset: {path}")
    if int(payload.get("source_count", -1)) != int(source_count):
        raise ValueError(f"Oxford source count mismatch: {path}")
    if int(payload.get("target_count", -1)) != int(target_count):
        raise ValueError(f"Oxford target count mismatch: {path}")
    if payload.get("source_labels_sha256") != source_labels_sha256:
        raise ValueError(f"Oxford source labels mismatch: {path}")
    if payload.get("target_labels_sha256") != target_labels_sha256:
        raise ValueError(f"Oxford target labels mismatch: {path}")
    return payload


def verify_ood_selection_manifest(
    path: str | Path,
    *,
    target_dataset: str,
    source_dataset: str,
    source_count: int,
    source_labels_sha256: str,
    level: float,
    known_count: int,
) -> np.ndarray:
    payload = load_manifest(path)
    if payload.get("target_dataset") != target_dataset or payload.get("source_dataset") != source_dataset:
        raise ValueError(f"OOD selection domain mismatch: {path}")
    if int(payload.get("source_count", -1)) != int(source_count):
        raise ValueError(f"OOD selection source count mismatch: {path}")
    if payload.get("source_labels_sha256") != source_labels_sha256:
        raise ValueError(f"OOD selection source labels mismatch: {path}")
    if not np.isclose(float(payload.get("contamination_level")), float(level)):
        raise ValueError(f"OOD selection level mismatch: {path}")
    if int(payload.get("known_count", -1)) != int(known_count):
        raise ValueError(f"OOD selection known count mismatch: {path}")
    expected_count = int(np.ceil(level / (1.0 - level) * known_count))
    selected = np.asarray(payload.get("selected_indices", []), dtype=np.int64)
    if len(selected) != expected_count or len(np.unique(selected)) != len(selected):
        raise ValueError(f"OOD selection count or uniqueness mismatch: {path}")
    if np.any(selected < 0) or np.any(selected >= source_count):
        raise ValueError(f"OOD selection indices out of range: {path}")
    selection_seed = payload.get("selection_seed")
    if selection_seed is None:
        raise ValueError(f"OOD selection manifest is missing selection_seed: {path}")
    expected = np.random.default_rng(int(selection_seed)).permutation(source_count)[:expected_count]
    if not np.array_equal(selected, expected):
        raise ValueError(f"OOD selection indices do not match selection_seed: {path}")
    return selected


def holm_adjust(p_values: list[float] | np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Return Holm adjusted p-values and reject decisions in original order."""

    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or np.any(~np.isfinite(values)):
        raise ValueError("Holm correction requires finite one-dimensional p-values")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.maximum.accumulate((len(values) - np.arange(len(values))) * values[order])
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    reject_sorted = np.empty(len(values), dtype=bool)
    running = True
    for position, value in enumerate(values[order]):
        running = running and bool(value <= alpha / (len(values) - position))
        reject_sorted[position] = running
    reject = np.empty_like(reject_sorted)
    reject[order] = reject_sorted
    return adjusted, reject


def heldout_lock_hash(lock: dict[str, Any]) -> str:
    normalized = copy.deepcopy(lock)
    normalized.setdefault("provenance", {})["lock_sha256"] = None
    return canonical_hash(normalized)


def verify_heldout_lock(
    lock: dict[str, Any],
    *,
    root: str | Path,
    parent_lock: dict[str, Any],
    parent_lock_path: str | Path,
    config_path: str | Path | None = None,
) -> None:
    provenance = lock.get("provenance")
    if not isinstance(provenance, dict):
        raise TypeError("held-out lock is missing provenance")
    if lock.get("status") not in {"prepared", "locked"}:
        raise ValueError("held-out lock status must be prepared or locked")
    if provenance.get("lock_sha256") != heldout_lock_hash(lock):
        raise ValueError("held-out lock self-hash does not match")
    parent_hash = parent_lock.get("provenance", {}).get("lock_sha256")
    if provenance.get("parent_lock_sha256") != parent_hash:
        raise ValueError("held-out lock is based on a different development lock")
    parent_config_hash = parent_lock.get("provenance", {}).get("config_sha256")
    if not parent_config_hash or provenance.get("config_sha256") != parent_config_hash:
        raise ValueError("held-out lock config hash does not match the development lock")
    if config_path is not None:
        from .provenance import config_sha256

        if provenance.get("config_sha256") != config_sha256(config_path):
            raise ValueError("held-out lock config hash does not match the pilot config")
    parent_path = Path(parent_lock_path)
    if parent_path.is_absolute():
        parent_path = parent_path.relative_to(Path(root).resolve())
    if provenance.get("parent_lock_path") != parent_path.as_posix():
        raise ValueError("held-out parent lock path does not match")
    code_files = provenance.get("code_files")
    if not isinstance(code_files, list) or not code_files:
        raise ValueError("held-out lock code_files is missing")
    from .provenance import code_sha256

    actual_code = code_sha256(root, tuple(str(path) for path in code_files))
    if provenance.get("code_sha256") != actual_code:
        raise ValueError("held-out protocol code hash does not match")
    for relative_path, expected_hash in provenance.get("artifacts", {}).items():
        path = Path(root) / str(relative_path)
        if file_sha256(path) != expected_hash:
            raise ValueError(f"held-out artifact hash mismatch: {relative_path}")
    heldout = lock.get("heldout", {})
    heldout_manifest_path = heldout.get("source_split_manifest")
    if heldout_manifest_path:
        heldout_manifest = load_manifest(Path(root) / str(heldout_manifest_path))
        if heldout_manifest.get("dataset") != lock["datasets"][0]:
            raise ValueError("held-out split manifest dataset does not match the lock")
        indices = np.asarray(heldout_manifest.get("heldout_indices", []), dtype=np.int64)
        if len(indices) != int(heldout_manifest.get("heldout_count", -1)):
            raise ValueError("held-out split manifest count does not match its indices")
        if len(np.unique(indices)) != len(indices) or np.any(indices < 0):
            raise ValueError("held-out split manifest indices are not unique and non-negative")
        parent_manifest_path = next(
            (
                relative_path
                for relative_path in parent_lock.get("provenance", {}).get("split_manifests", {})
                if Path(relative_path).name == f"{heldout_manifest['dataset']}_split.json"
            ),
            None,
        )
        if parent_manifest_path is not None:
            parent_manifest = load_manifest(Path(root) / str(parent_manifest_path))
            if heldout_manifest.get("parent_manifest_sha256") != parent_manifest.get("manifest_sha256"):
                raise ValueError("held-out split manifest is not tied to the development split manifest")
        if int(heldout_manifest.get("calibration_overlap_count", -1)) != 0:
            raise ValueError("held-out split overlaps the calibration partition")
        if int(heldout_manifest.get("development_target_overlap_count", -1)) != 0:
            raise ValueError("held-out split overlaps the development target partition")


def acceptance_fields(record: dict[str, Any]) -> set[str]:
    checks = record.get("acceptance_checks")
    return set(checks) if isinstance(checks, dict) else set()


def prediction_change_acceptance(
    metrics: dict[str, Any], rules: dict[str, Any]
) -> tuple[bool, str]:
    """Require adaptation to change predictions or prove a safe no-op."""

    try:
        change_rate = float(metrics["known_prediction_change_rate"])
        minimum = float(rules["min_known_prediction_change_rate"])
    except (KeyError, TypeError, ValueError):
        return False, "missing prediction-change telemetry"
    if np.isfinite(change_rate) and change_rate >= minimum:
        return True, "prediction change threshold met"
    if rules.get("prediction_change_policy", "strict") != "change_or_safe_rejection":
        return False, "prediction change threshold not met"
    try:
        known_samples = int(metrics["known_samples"])
        ood_samples = int(metrics["ood_samples"])
        accepted_known = int(metrics["accepted_known_count"])
        updated_known = int(metrics["updated_known_count"])
        rejected_known = int(metrics["rejected_known_count"])
    except (KeyError, TypeError, ValueError):
        return False, "missing safe-rejection telemetry"
    requires_no_ood = bool(rules.get("safe_rejection_requires_no_ood", True))
    safe_rejection = (
        known_samples > 0
        and (not requires_no_ood or ood_samples == 0)
        and accepted_known == 0
        and updated_known == 0
        and rejected_known == known_samples
    )
    if safe_rejection:
        return True, "all known items rejected before adaptation"
    return False, "prediction change threshold not met and safe rejection not proven"
