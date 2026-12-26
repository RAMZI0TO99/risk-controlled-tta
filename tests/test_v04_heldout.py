from __future__ import annotations

import json
from pathlib import Path

import pytest

from rctta.provenance import loaded_yaml
from rctta.v04_heldout import heldout_lock_hash, verify_v04_heldout_lock
from scripts.audit_v04_heldout import _expected_keys
from scripts.run_v04_heldout import (
    _development_reserved_indices,
    _heldout_selection_indices,
    _load_contract,
)
from tests._artifact_guards import v04_source_artifacts_materialized

ROOT = Path(__file__).parents[1]
LOCK_PATH = ROOT / "configs" / "v0.4.0_heldout_lock.yaml"


def test_heldout_dry_run_does_not_require_external_sources() -> None:
    config, lock = _load_contract(
        ROOT,
        ROOT / "configs" / "v0.4.0_heldout.yaml",
        LOCK_PATH,
        True,
    )
    assert config["evaluation"]["target_limit"] == 5000
    assert lock["status"] == "prepared"
    assert lock["heldout"]["evaluation_allowed"] is False


@pytest.mark.skipif(
    not v04_source_artifacts_materialized(ROOT),
    reason="v0.4 held-out source artifacts are not materialized in this checkout",
)
def test_prepared_v04_heldout_lock_verifies_and_remains_closed() -> None:
    lock = loaded_yaml(LOCK_PATH)
    verify_v04_heldout_lock(lock, root=ROOT, lock_path=LOCK_PATH, require_locked=False)
    assert lock["status"] == "prepared"
    assert lock["heldout"]["evaluation_allowed"] is False
    assert lock["provenance"]["lock_sha256"] == heldout_lock_hash(lock)
    manifest = json.loads(
        (ROOT / "configs" / "splits" / "cifar100_heldout_split.json").read_text(encoding="utf-8")
    )
    assert manifest["heldout_count"] == 5000
    assert manifest["calibration_overlap_count"] == 0
    assert manifest["development_target_overlap_count"] == 0


@pytest.mark.skipif(
    not v04_source_artifacts_materialized(ROOT),
    reason="v0.4 held-out source artifacts are not materialized in this checkout",
)
def test_prepared_v04_heldout_lock_refuses_execution() -> None:
    lock = loaded_yaml(LOCK_PATH)
    with pytest.raises(ValueError, match="evaluation is closed"):
        verify_v04_heldout_lock(lock, root=ROOT, lock_path=LOCK_PATH, require_locked=True)


def test_heldout_ood_selection_excludes_development_reservation() -> None:
    reserved = _development_reserved_indices(10_000, 128)
    selected = _heldout_selection_indices(10_000, 5_000, 0.20, 17, 1_000_000, reserved)
    assert len(selected) == 1_250
    assert reserved.isdisjoint(int(index) for index in selected)


def test_heldout_audit_expected_matrix_is_complete() -> None:
    lock = loaded_yaml(LOCK_PATH)
    keys = _expected_keys(lock)
    assert len(keys) == 1_500
    assert len(set(keys)) == len(keys)
