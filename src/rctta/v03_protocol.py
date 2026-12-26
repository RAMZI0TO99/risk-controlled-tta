"""Fail-closed checks for the v0.3 prompt, split, and stream contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .prompts import load_prompt_mapping
from .provenance import file_sha256
from .streams import make_stream_indices


def validate_prompt_mapping(
    path: str | Path,
    *,
    required_datasets: tuple[str, ...] = ("oxford_iiit_pet", "eurosat", "cifar10", "cifar100"),
) -> dict[str, Any]:
    """Validate prompt-list lengths, uniqueness, and source order."""

    source = Path(path)
    mapping = load_prompt_mapping(source)
    if mapping is None:
        raise ValueError(f"Prompt mapping is missing: {source}")
    datasets = mapping["datasets"]
    for dataset_name in required_datasets:
        entry = datasets.get(dataset_name)
        if not isinstance(entry, dict):
            raise TypeError(f"Prompt mapping is missing dataset {dataset_name}")
        source_names = entry.get("source_class_names")
        prompt_names = entry.get("prompt_class_names")
        if not isinstance(source_names, list) or not isinstance(prompt_names, list):
            raise TypeError(f"Prompt mapping lists are missing for {dataset_name}")
        if len(source_names) != len(prompt_names) or not source_names:
            raise ValueError(f"Prompt mapping lengths do not match for {dataset_name}")
        normalized = [" ".join(str(name).replace("_", " ").split()) for name in prompt_names]
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"Prompt mapping contains duplicate names for {dataset_name}")
    return mapping


def validate_fixed_splits(
    root: str | Path,
    split_entries: list[dict[str, Any]],
    *,
    stream_seeds: tuple[int, ...],
) -> list[dict[str, Any]]:
    """Verify locked split files and their independence from stream seeds."""

    if not stream_seeds or len(set(stream_seeds)) != len(stream_seeds):
        raise ValueError("stream seeds must be non-empty and unique")
    root_path = Path(root)
    results: list[dict[str, Any]] = []
    for entry in split_entries:
        relative = str(entry["path"])
        path = root_path / relative
        if file_sha256(path) != str(entry["sha256"]):
            raise ValueError(f"fixed split hash mismatch: {relative}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("dataset") != entry.get("dataset"):
            raise ValueError(f"fixed split dataset mismatch: {relative}")
        if not isinstance(payload.get("manifest_sha256"), str):
            raise TypeError(f"fixed split manifest hash is missing: {relative}")
        if "stream_seed" in payload or "stream_seeds" in payload:
            raise ValueError(f"fixed split embeds stream-specific state: {relative}")
        results.append(
            {
                "dataset": str(entry["dataset"]),
                "path": relative.replace("\\", "/"),
                "sha256": str(entry["sha256"]),
                "stream_seeds": [int(seed) for seed in stream_seeds],
            }
        )
    return results


def assert_dirichlet_alpha_changes_statistics() -> dict[str, float]:
    """Run a small deterministic contract check for true Dirichlet slots."""

    labels = np.repeat(np.arange(8, dtype=np.int64), 200)
    low = make_stream_indices(labels, "dirichlet", seed=17, dirichlet_alpha=0.05, dirichlet_num_slots=20)
    high = make_stream_indices(labels, "dirichlet", seed=17, dirichlet_alpha=10.0, dirichlet_num_slots=20)
    if np.array_equal(low, high):
        raise ValueError("Dirichlet alpha did not change the stream order")

    def concentration(order: np.ndarray) -> float:
        chunks = np.array_split(labels[order], 20)
        return float(
            np.mean([np.bincount(chunk, minlength=8).max() / len(chunk) for chunk in chunks])
        )

    low_value = concentration(low)
    high_value = concentration(high)
    if low_value <= high_value:
        raise ValueError("Dirichlet alpha did not change stream concentration")
    return {"low_alpha_concentration": low_value, "high_alpha_concentration": high_value}
