from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from rctta.provenance import file_sha256
from rctta.v03_datasets import load_v03_dataset
from rctta.v03_heldout import heldout_lock_hash, verify_v03_heldout_lock
from rctta.v03_protocol import validate_fixed_splits

ROOT = Path(__file__).parents[1]


def test_locked_splits_are_independent_of_all_stream_seeds() -> None:
    lock = yaml.safe_load(
        (ROOT / "configs" / "v0.3.0_protocol_lock.yaml").read_text(encoding="utf-8")
    )
    entries = lock["bootstrap"]["fixed_splits"]
    results = validate_fixed_splits(
        ROOT,
        entries,
        stream_seeds=tuple(lock["protocol"]["stream_contract"]["stream_seeds"]),
    )
    assert len(results) == 3
    assert all(item["stream_seeds"] == [17, 23, 29, 31, 37] for item in results)


def test_v03_corruption_suite_and_bounded_config_are_locked() -> None:
    lock = yaml.safe_load(
        (ROOT / "configs" / "v0.3.0_protocol_lock.yaml").read_text(encoding="utf-8")
    )
    suite = lock["protocol"]["heldout_corruption_suite"]
    assert suite["scenarios"] == [
        "clean",
        "blur_s5",
        "noise_s5",
        "jpeg_s5",
        "low_light_s5",
    ]
    assert suite["ood_source"] == "cifar100"
    config_path = ROOT / "configs" / "v0.3.0_bounded.yaml"
    assert file_sha256(config_path) == lock["bootstrap"]["evaluation_config"]["sha256"]


def test_cifar100_adapter_uses_locked_prompt_order() -> None:
    archive = ROOT / "data" / "raw" / "cifar100" / "cifar-100-python.tar.gz"
    extracted = ROOT / "data" / "raw" / "cifar100" / "cifar-100-python" / "test"
    if not archive.is_file() or not extracted.is_file():
        pytest.skip("CIFAR-100 external artifact is not materialized in this checkout")
    info = load_v03_dataset("cifar100", ROOT / "data" / "raw", None, download=False)
    assert len(info.labels) == 10000
    assert len(info.class_names) == 100
    assert info.class_names[1] == "aquarium fish"


def test_split_contract_rejects_stream_specific_manifest(tmp_path: Path) -> None:
    source = ROOT / "configs" / "splits" / "eurosat_split.json"
    destination = tmp_path / "split.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    data["stream_seed"] = 17
    destination.write_text(json.dumps(data) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stream-specific"):
        validate_fixed_splits(
            tmp_path,
            [{"dataset": "eurosat", "path": "split.json", "sha256": file_sha256(destination)}],
            stream_seeds=(17, 23),
        )


def test_v03_heldout_lock_binds_cifar100_and_five_seed_protocol() -> None:
    archive = ROOT / "data" / "raw" / "cifar100" / "cifar-100-python.tar.gz"
    extracted = ROOT / "data" / "raw" / "cifar100" / "cifar-100-python" / "test"
    if not archive.is_file() or not extracted.is_file():
        pytest.skip("CIFAR-100 external artifact is not materialized in this checkout")
    lock_path = ROOT / "configs" / "v0.3.0_heldout_lock.yaml"
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    verify_v03_heldout_lock(
        lock,
        root=ROOT,
        lock_path=lock_path,
        parent_protocol_lock_path=ROOT / "configs" / "v0.3.0_protocol_lock.yaml",
        config_path=ROOT / "configs" / "v0.3.0_bounded.yaml",
    )
    assert lock["provenance"]["lock_sha256"] == heldout_lock_hash(lock)
    assert lock["heldout"]["ood_source"] == "cifar100"
    assert lock["seeds"] == [41, 43, 47, 53, 59]
    assert len(lock["heldout"]["scenarios"]) == 8
