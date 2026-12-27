from __future__ import annotations

import copy
import json
import subprocess
import sys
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
CHECKPOINT = ROOT / loaded_yaml(LOCK_PATH)["provenance"]["model_checkpoint"]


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


def test_heldout_audit_direct_entry_point_is_importable() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "audit_v04_heldout.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--receipts-root" in result.stdout


def test_heldout_audit_missing_receipts_root_reports_fail_closed(tmp_path: Path) -> None:
    receipts_root = tmp_path / "missing_receipts"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "audit_v04_heldout.py"),
            "--receipts-root",
            str(receipts_root),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert '"status": "FAIL"' in result.stdout
    assert (receipts_root / "heldout_audit.json").is_file()


def test_heldout_dry_run_and_preflight_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        _load_contract(
            ROOT,
            ROOT / "configs/v0.4.0_heldout.yaml",
            LOCK_PATH,
            True,
            True,
        )


@pytest.mark.skipif(
    not v04_source_artifacts_materialized(ROOT) or not CHECKPOINT.is_file(),
    reason="v0.4 source data or model checkpoint is unavailable",
)
def test_heldout_preflight_verifies_external_inputs_without_opening_lock() -> None:
    _config, lock = _load_contract(
        ROOT,
        ROOT / "configs/v0.4.0_heldout.yaml",
        LOCK_PATH,
        False,
        True,
    )
    assert lock["status"] == "prepared"
    assert lock["heldout"]["evaluation_allowed"] is False


@pytest.mark.skipif(
    not v04_source_artifacts_materialized(ROOT) or not CHECKPOINT.is_file(),
    reason="v0.4 source data or model checkpoint is unavailable",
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


def test_prepared_v04_heldout_lock_refuses_execution() -> None:
    lock = loaded_yaml(LOCK_PATH)
    with pytest.raises(ValueError, match="evaluation is closed"):
        verify_v04_heldout_lock(lock, root=ROOT, lock_path=LOCK_PATH, require_locked=True)


@pytest.mark.parametrize("permission", [True, 0, None])
def test_prepared_lock_requires_explicit_false(permission) -> None:
    lock = loaded_yaml(LOCK_PATH)
    lock["heldout"]["evaluation_allowed"] = permission
    lock["provenance"]["lock_sha256"] = heldout_lock_hash(lock)
    with pytest.raises(ValueError, match="evaluation_allowed"):
        verify_v04_heldout_lock(lock, root=ROOT, lock_path=LOCK_PATH, verify_external_inputs=False)


@pytest.mark.parametrize("input_name", ["uv.lock", "checkpoint", "policy"])
def test_prepared_lock_rejects_removed_inputs_even_after_rehash(input_name: str) -> None:
    lock = loaded_yaml(LOCK_PATH)
    provenance = lock["provenance"]
    if input_name == "policy":
        provenance["code_files"].remove("src/rctta/protocol.py")
    else:
        path = provenance["model_checkpoint"] if input_name == "checkpoint" else input_name
        del provenance["artifacts"][path]
    provenance["lock_sha256"] = heldout_lock_hash(lock)
    with pytest.raises(ValueError, match="artifact bindings|policy code"):
        verify_v04_heldout_lock(lock, root=ROOT, lock_path=LOCK_PATH, verify_external_inputs=False)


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


def test_heldout_lock_requires_artifact_bindings() -> None:
    lock = loaded_yaml(LOCK_PATH)
    mutated = copy.deepcopy(lock)
    del mutated["provenance"]["artifacts"]
    mutated["provenance"]["lock_sha256"] = heldout_lock_hash(mutated)
    with pytest.raises(ValueError, match="artifact hashes are missing"):
        verify_v04_heldout_lock(
            mutated,
            root=ROOT,
            lock_path=LOCK_PATH,
            require_locked=False,
            verify_external_inputs=False,
        )


def test_heldout_lock_rejects_missing_provenance_without_attribute_error() -> None:
    lock = loaded_yaml(LOCK_PATH)
    mutated = copy.deepcopy(lock)
    mutated["provenance"] = None
    with pytest.raises(TypeError, match="missing provenance"):
        verify_v04_heldout_lock(
            mutated,
            root=ROOT,
            lock_path=LOCK_PATH,
            require_locked=False,
            verify_external_inputs=False,
        )


def test_heldout_lock_requires_manifest_count_to_match_target_count() -> None:
    lock = loaded_yaml(LOCK_PATH)
    mutated = copy.deepcopy(lock)
    mutated["heldout"]["target_count"] = 4_999
    mutated["provenance"]["lock_sha256"] = heldout_lock_hash(mutated)
    with pytest.raises(ValueError, match="does not match the lock target_count"):
        verify_v04_heldout_lock(
            mutated,
            root=ROOT,
            lock_path=LOCK_PATH,
            require_locked=False,
            verify_external_inputs=False,
        )
