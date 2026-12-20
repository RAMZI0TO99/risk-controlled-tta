"""Deterministic, class-aware index splits."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def stratified_indices(
    labels: list[int] | np.ndarray,
    *,
    calibration_fraction: float,
    target_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return calibration, target, and unused indices without overlap."""

    if calibration_fraction < 0 or target_fraction <= 0 or calibration_fraction + target_fraction > 1:
        raise ValueError("fractions must satisfy calibration >= 0, target > 0, and sum <= 1")
    labels_array = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    groups: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels_array):
        groups[int(label)].append(index)
    calibration: list[int] = []
    target: list[int] = []
    unused: list[int] = []
    for label in sorted(groups):
        indices = np.asarray(groups[label], dtype=np.int64)
        rng.shuffle(indices)
        calibration_count = round(len(indices) * calibration_fraction)
        target_count = round(len(indices) * target_fraction)
        calibration.extend(indices[:calibration_count].tolist())
        target.extend(indices[calibration_count : calibration_count + target_count].tolist())
        unused.extend(indices[calibration_count + target_count :].tolist())
    return (
        np.asarray(sorted(calibration), dtype=np.int64),
        np.asarray(sorted(target), dtype=np.int64),
        np.asarray(sorted(unused), dtype=np.int64),
    )


def _array_digest(values: np.ndarray) -> str:
    array = np.asarray(values, dtype=np.int64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def _manifest_digest(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_split_manifest(
    path: str | Path,
    *,
    dataset: str,
    labels: list[int] | np.ndarray,
    calibration_indices: np.ndarray,
    target_indices: np.ndarray,
    unused_indices: np.ndarray,
    split_seed: int,
    calibration_fraction: float,
    target_fraction: float,
) -> str:
    """Persist a deterministic split and return its content hash."""

    labels_array = np.asarray(labels, dtype=np.int64)
    payload: dict[str, object] = {
        "dataset": dataset,
        "split_seed": int(split_seed),
        "calibration_fraction": float(calibration_fraction),
        "target_fraction": float(target_fraction),
        "label_count": len(labels_array),
        "labels_sha256": _array_digest(labels_array),
        "calibration_indices": np.asarray(calibration_indices, dtype=np.int64).tolist(),
        "target_indices": np.asarray(target_indices, dtype=np.int64).tolist(),
        "unused_indices": np.asarray(unused_indices, dtype=np.int64).tolist(),
    }
    manifest_hash = _manifest_digest(payload)
    payload["manifest_sha256"] = manifest_hash
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_hash


def load_split_manifest(
    path: str | Path,
    *,
    dataset: str,
    labels: list[int] | np.ndarray,
    split_seed: int | None = None,
    calibration_fraction: float | None = None,
    target_fraction: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load and validate a persisted split manifest."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    labels_array = np.asarray(labels, dtype=np.int64)
    expected_hash = payload.pop("manifest_sha256", None)
    if expected_hash is None or expected_hash != _manifest_digest(payload):
        raise ValueError(f"Split manifest hash mismatch: {source}")
    if payload.get("dataset") != dataset:
        raise ValueError(f"Split manifest dataset mismatch: {source}")
    if split_seed is not None and payload.get("split_seed") != int(split_seed):
        raise ValueError(f"Split manifest seed mismatch: {source}")
    if calibration_fraction is not None and not np.isclose(
        float(payload.get("calibration_fraction")), float(calibration_fraction)
    ):
        raise ValueError(f"Split manifest calibration fraction mismatch: {source}")
    if target_fraction is not None and not np.isclose(
        float(payload.get("target_fraction")), float(target_fraction)
    ):
        raise ValueError(f"Split manifest target fraction mismatch: {source}")
    if payload.get("label_count") != len(labels_array):
        raise ValueError(f"Split manifest label count mismatch: {source}")
    if payload.get("labels_sha256") != _array_digest(labels_array):
        raise ValueError(f"Split manifest labels mismatch: {source}")
    calibration = np.asarray(payload["calibration_indices"], dtype=np.int64)
    target = np.asarray(payload["target_indices"], dtype=np.int64)
    unused = np.asarray(payload["unused_indices"], dtype=np.int64)
    partitions = np.concatenate([calibration, target, unused])
    if len(partitions) != len(labels_array) or len(np.unique(partitions)) != len(labels_array):
        raise ValueError(f"Split manifest is not a complete disjoint partition: {source}")
    if not np.array_equal(np.sort(partitions), np.arange(len(labels_array), dtype=np.int64)):
        raise ValueError(f"Split manifest indices are out of range: {source}")
    return calibration, target, unused, str(expected_hash)


def get_or_create_stratified_split(
    path: str | Path,
    *,
    dataset: str,
    labels: list[int] | np.ndarray,
    calibration_fraction: float,
    target_fraction: float,
    split_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load one canonical split and refuse silent regeneration after creation."""

    destination = Path(path)
    if destination.exists():
        return load_split_manifest(
            destination,
            dataset=dataset,
            labels=labels,
            split_seed=split_seed,
            calibration_fraction=calibration_fraction,
            target_fraction=target_fraction,
        )
    calibration, target, unused = stratified_indices(
        labels,
        calibration_fraction=calibration_fraction,
        target_fraction=target_fraction,
        seed=split_seed,
    )
    manifest_hash = write_split_manifest(
        destination,
        dataset=dataset,
        labels=labels,
        calibration_indices=calibration,
        target_indices=target,
        unused_indices=unused,
        split_seed=split_seed,
        calibration_fraction=calibration_fraction,
        target_fraction=target_fraction,
    )
    return calibration, target, unused, manifest_hash

