"""Provenance helpers for v0.4 development OOD source pools."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import load_manifest, manifest_hash
from .provenance import file_sha256
from .v03_datasets import load_v03_dataset

OOD_SOURCES = ("eurosat", "oxford_iiit_pet", "cifar10")
STREAM_SEEDS = (17, 23, 29, 31, 37)
CONTAMINATION_LEVELS = (0.05, 0.1, 0.2)


def label_digest(labels: list[int] | np.ndarray) -> str:
    """Hash a contiguous int64 label vector."""

    return hashlib.sha256(np.asarray(labels, dtype=np.int64).tobytes()).hexdigest()


def _source_split(name: str) -> str:
    return "test" if name in {"oxford_iiit_pet", "cifar10"} else "full"


def build_source_entry(root: str | Path, name: str, prompt_mapping_sha256: str) -> dict[str, Any]:
    """Load one OOD source and return its label and prompt provenance."""

    data_root = Path(root) / "data" / "raw"
    info = load_v03_dataset(
        name,
        data_root,
        transform=None,
        split=_source_split(name) if name == "oxford_iiit_pet" else None,
        download=False,
    )
    return {
        "dataset": name,
        "split": _source_split(name),
        "relative_root": "data/raw",
        "source_count": len(info.labels),
        "source_labels_sha256": label_digest(info.labels),
        "class_count": len(info.class_names),
        "prompt_mapping_path": "configs/prompt_mappings.yaml",
        "prompt_mapping_sha256": prompt_mapping_sha256,
    }


def build_ood_manifest(
    root: str | Path,
    output: str | Path,
    *,
    prompt_mapping_sha256: str,
    known_split_path: str = "configs/splits/cifar100_split.json",
) -> str:
    """Write a deterministic manifest for the three v0.4 OOD pools."""

    root_path = Path(root)
    known_split = json.loads((root_path / known_split_path).read_text(encoding="utf-8"))
    known_count = len(known_split.get("target_indices", []))
    if known_count <= 0:
        raise ValueError("CIFAR-100 target split is empty")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "protocol_cycle": "v0.4.0",
        "target_dataset": "cifar100",
        "known_split_manifest": known_split_path,
        "known_target_count": known_count,
        "sources": [build_source_entry(root_path, name, prompt_mapping_sha256) for name in OOD_SOURCES],
        "selection_contract": {
            "stream_seeds": list(STREAM_SEEDS),
            "contamination_levels": list(CONTAMINATION_LEVELS),
            "selection_seed_formula": "seed * 1000 + round(level * 100)",
            "selection_method": "numpy.default_rng(seed).permutation(source_count)[:ceil(level/(1-level)*known_count)]",
        },
    }
    payload["manifest_sha256"] = manifest_hash(payload)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return file_sha256(destination)


def verify_ood_manifest(
    path: str | Path,
    *,
    root: str | Path,
    prompt_mapping_sha256: str,
    verify_sources: bool = True,
) -> dict[str, Any]:
    """Verify manifest integrity and optionally reload every local source pool."""

    root_path = Path(root)
    payload = load_manifest(path)
    if payload.get("protocol_cycle") != "v0.4.0" or payload.get("target_dataset") != "cifar100":
        raise ValueError("v0.4 OOD manifest target contract is incorrect")
    if payload.get("known_target_count", 0) <= 0:
        raise ValueError("v0.4 OOD manifest known target count is invalid")
    sources = payload.get("sources")
    if not isinstance(sources, list) or [item.get("dataset") for item in sources] != list(OOD_SOURCES):
        raise ValueError("v0.4 OOD source list is incorrect")
    for entry in sources:
        if entry.get("prompt_mapping_sha256") != prompt_mapping_sha256:
            raise ValueError(f"prompt mapping hash mismatch for {entry.get('dataset')}")
        if verify_sources:
            actual = build_source_entry(root_path, str(entry["dataset"]), prompt_mapping_sha256)
            for key in ("source_count", "source_labels_sha256", "class_count", "split"):
                if actual[key] != entry.get(key):
                    raise ValueError(f"OOD source provenance mismatch for {entry['dataset']}: {key}")
    selection = payload.get("selection_contract")
    if not isinstance(selection, dict):
        raise TypeError("v0.4 OOD selection contract is missing")
    if tuple(selection.get("stream_seeds", [])) != STREAM_SEEDS:
        raise ValueError("v0.4 OOD selection seeds are incorrect")
    if tuple(float(value) for value in selection.get("contamination_levels", [])) != CONTAMINATION_LEVELS:
        raise ValueError("v0.4 OOD contamination levels are incorrect")
    return payload
