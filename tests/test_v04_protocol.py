from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rctta.prompts import load_prompt_mapping, resolve_prompt_names
from rctta.splits import load_split_manifest
from scripts.build_cifar100_split import build_split_from_labels

ROOT = Path(__file__).parents[1]
PROMPT_MAPPING = ROOT / "configs" / "prompt_mappings.yaml"


def test_cifar100_prompt_mapping_resolves_every_source_class() -> None:
    mapping = load_prompt_mapping(PROMPT_MAPPING)
    assert mapping is not None
    source_names = mapping["datasets"]["cifar100"]["source_class_names"]
    resolved = resolve_prompt_names("cifar100", source_names, PROMPT_MAPPING)
    assert resolved is not None
    assert len(resolved) == 100
    assert len(set(resolved)) == 100
    assert resolved[1] == "aquarium fish"
    assert all(name == " ".join(name.split()) for name in resolved)


def test_cifar100_split_builder_is_deterministic_and_complete(tmp_path: Path) -> None:
    labels = np.repeat(np.arange(100, dtype=np.int64), 10)
    output = tmp_path / "cifar100_split.json"
    first_hash = build_split_from_labels(labels, output)
    first = json.loads(output.read_text(encoding="utf-8"))
    second_hash = build_split_from_labels(labels, output)
    second = json.loads(output.read_text(encoding="utf-8"))
    assert first_hash == second_hash == first["manifest_sha256"] == second["manifest_sha256"]
    assert first == second

    calibration, target, unused, manifest_hash = load_split_manifest(
        output,
        dataset="cifar100",
        labels=labels,
        split_seed=17,
        calibration_fraction=0.15,
        target_fraction=0.35,
    )
    assert manifest_hash == first_hash
    assert len(calibration) == 200
    assert len(target) == 400
    assert len(unused) == 400
    assert len(np.unique(np.concatenate([calibration, target, unused]))) == len(labels)


def test_cifar100_split_builder_refuses_changed_labels(tmp_path: Path) -> None:
    labels = np.repeat(np.arange(100, dtype=np.int64), 10)
    output = tmp_path / "cifar100_split.json"
    build_split_from_labels(labels, output)
    changed = labels.copy()
    changed[0] = 99
    try:
        load_split_manifest(
            output,
            dataset="cifar100",
            labels=changed,
            split_seed=17,
            calibration_fraction=0.15,
            target_fraction=0.35,
        )
    except ValueError as error:
        assert "labels mismatch" in str(error)
    else:
        raise AssertionError("changed CIFAR-100 labels must invalidate the split")
