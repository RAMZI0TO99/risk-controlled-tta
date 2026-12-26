import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from rctta.protocol import (
    holm_adjust,
    manifest_hash,
    prediction_change_acceptance,
    verify_heldout_lock,
    verify_ood_selection_manifest,
)
from rctta.provenance import file_sha256, loaded_yaml, verify_lock_provenance


def _load_accept_heldout():
    module_path = Path(__file__).parents[1] / "scripts" / "accept_heldout.py"
    spec = importlib.util.spec_from_file_location("accept_heldout_module", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ACCEPT_HELDOUT = _load_accept_heldout()
_accept_record = _ACCEPT_HELDOUT._accept_record
_validate_receipt_provenance_and_artifacts = (
    _ACCEPT_HELDOUT._validate_receipt_provenance_and_artifacts
)


def test_ood_selection_manifest_is_deterministic(tmp_path: Path) -> None:
    source_count = 20
    known_count = 10
    level = 0.2
    selection_seed = 123
    expected_count = int(np.ceil(level / (1.0 - level) * known_count))
    selected = np.random.default_rng(selection_seed).permutation(source_count)[:expected_count]
    payload = {
        "target_dataset": "target",
        "source_dataset": "source",
        "source_count": source_count,
        "source_labels_sha256": "labels",
        "contamination_level": level,
        "known_count": known_count,
        "selection_seed": selection_seed,
        "selected_indices": selected.tolist(),
    }
    payload["manifest_sha256"] = manifest_hash(payload)
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    result = verify_ood_selection_manifest(
        path,
        target_dataset="target",
        source_dataset="source",
        source_count=source_count,
        source_labels_sha256="labels",
        level=level,
        known_count=known_count,
    )
    assert np.array_equal(result, selected)

    payload["selected_indices"][0] = (payload["selected_indices"][0] + 1) % source_count
    payload["manifest_sha256"] = manifest_hash(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="selection_seed"):
        verify_ood_selection_manifest(
            path,
            target_dataset="target",
            source_dataset="source",
            source_count=source_count,
            source_labels_sha256="labels",
            level=level,
            known_count=known_count,
        )


def test_holm_adjustment_preserves_original_order() -> None:
    adjusted, reject = holm_adjust([0.001, 0.04, 0.02], alpha=0.05)
    assert np.allclose(adjusted, [0.003, 0.04, 0.04])
    assert reject.tolist() == [True, True, True]


def test_prediction_change_acceptance_allows_safe_known_rejection() -> None:
    rules = {
        "min_known_prediction_change_rate": 0.0001,
        "prediction_change_policy": "change_or_safe_rejection",
        "safe_rejection_requires_no_ood": True,
    }
    metrics = {
        "known_prediction_change_rate": 0.0,
        "known_samples": 100,
        "ood_samples": 0,
        "accepted_known_count": 0,
        "updated_known_count": 0,
        "rejected_known_count": 100,
    }
    passed, reason = prediction_change_acceptance(metrics, rules)
    assert passed
    assert reason == "all known items rejected before adaptation"


def test_prediction_change_acceptance_requires_change_after_admission() -> None:
    rules = {
        "min_known_prediction_change_rate": 0.0001,
        "prediction_change_policy": "change_or_safe_rejection",
        "safe_rejection_requires_no_ood": True,
    }
    metrics = {
        "known_prediction_change_rate": 0.0,
        "known_samples": 100,
        "ood_samples": 0,
        "accepted_known_count": 1,
        "updated_known_count": 1,
        "rejected_known_count": 99,
    }
    passed, _ = prediction_change_acceptance(metrics, rules)
    assert not passed


def test_prediction_change_safe_rejection_does_not_cover_ood_streams() -> None:
    rules = {
        "min_known_prediction_change_rate": 0.0001,
        "prediction_change_policy": "change_or_safe_rejection",
        "safe_rejection_requires_no_ood": True,
    }
    metrics = {
        "known_prediction_change_rate": 0.0,
        "known_samples": 100,
        "ood_samples": 20,
        "accepted_known_count": 0,
        "updated_known_count": 0,
        "rejected_known_count": 100,
    }
    passed, _ = prediction_change_acceptance(metrics, rules)
    assert not passed


def test_prepared_heldout_lock_is_tied_to_development_lock() -> None:
    root = Path(__file__).parents[1]
    parent = loaded_yaml(root / "configs/evaluation_lock.yaml")
    heldout = loaded_yaml(root / "configs/heldout_evaluation_lock.yaml")
    config_path = root / "configs/pilot.yaml"
    required_artifacts = [
        root / str(relative_path)
        for lock in (parent, heldout)
        for relative_path in lock["provenance"].get("artifacts", {})
    ]
    if any(not path.is_file() for path in required_artifacts):
        pytest.skip("v0.2 external artifacts are not materialized in this checkout")
    verify_lock_provenance(parent, root=root, config_path=config_path)
    verify_heldout_lock(
        heldout,
        root=root,
        parent_lock=parent,
        parent_lock_path=Path("configs/evaluation_lock.yaml"),
        config_path=config_path,
    )


def test_both_locks_hash_adaptation_and_metrics_modules() -> None:
    root = Path(__file__).parents[1]
    parent = loaded_yaml(root / "configs/evaluation_lock.yaml")
    heldout = loaded_yaml(root / "configs/heldout_evaluation_lock.yaml")
    for lock in (parent, heldout):
        code_files = set(lock["provenance"]["code_files"])
        assert "src/rctta/adaptation.py" in code_files
        assert "src/rctta/metrics.py" in code_files


def _valid_heldout_record_and_rules() -> tuple[dict, dict]:
    rules = {
        "metrics": {
            "accuracy": {"direction": "maximize", "margin": 0.01},
            "ece": {"direction": "minimize", "margin": 0.02},
            "brier": {"direction": "minimize", "margin": 0.02},
        },
        "max_ood_updates": 0,
        "max_ood_admissions": 0,
        "max_ood_cache_occupancy": 0,
        "max_prototype_drift": 0.02,
        "min_known_prediction_change_rate": 0.0001,
        "prediction_change_policy": "change_or_safe_rejection",
        "safe_rejection_requires_no_ood": True,
        "multiplicity": {"method": "holm", "alpha": 0.05},
    }
    raw_p = [1.0 / 20001, 2.0 / 20001, 3.0 / 20001]
    adj_p, _ = holm_adjust(raw_p, alpha=0.05)
    record = {
        "evaluation_phase": "held_out",
        "run_id": "heldout_test",
        "dataset": "eurosat",
        "scenario": "clean",
        "stream_order": "random",
        "seed": 41,
        "method": "gated",
        "manifest_sha256": "abc",
        "threshold_artifact_sha256": "def",
        "known_samples": 100,
        "ood_samples": 0,
        "total_samples": 100,
        "target_labels_used_during_adaptation": False,
        "target_labels_used_during_calibration": False,
        "ood_labels_used_during_calibration": False,
        "base_known_metrics": {"accuracy": 0.50, "ece": 0.10, "brier": 0.60},
        "metrics": {
            "accuracy": 0.50,
            "ece": 0.10,
            "brier": 0.60,
            "known_samples": 100,
            "ood_samples": 0,
            "accepted_known_count": 10,
            "updated_known_count": 10,
            "rejected_known_count": 90,
            "known_prediction_change_rate": 0.01,
            "updated_ood_count": 0,
            "accepted_ood_count": 0,
            "ood_cache_occupancy": 0,
            "positive_cache_ood_size": 0,
            "negative_cache_ood_size": 0,
            "final_prototype_drift": 0.005,
        },
        "acceptance_checks": {
            "accuracy_margin": True,
            "ece_margin": True,
            "brier_margin": True,
            "ood_updates_zero": True,
            "ood_admissions_zero": True,
            "ood_cache_zero": True,
            "prototype_drift_bound": True,
            "prediction_change_or_safe_rejection": True,
            "noninferiority_holm": True,
        },
        "provenance": {},
        "multiplicity": {
            "method": "holm",
            "alpha": 0.05,
            "family": "dataset_scenario_order",
            "family_id": "eurosat:clean:random",
            "test": "paired_hierarchical_noninferiority_bootstrap",
            "resamples": 20000,
            "within_block_resamples": 64,
            "seed": 20261219,
            "metric_p_values": {
                "accuracy": raw_p[0],
                "ece": raw_p[1],
                "brier": raw_p[2],
            },
            "metric_holm_adjusted_p_values": {
                "accuracy": float(adj_p[0]),
                "ece": float(adj_p[1]),
                "brier": float(adj_p[2]),
            },
            "holm_adjusted_p_value": float(np.max(adj_p)),
            "holm_reject_all": True,
        },
        "stream_contract": {"scenario_manifest_sha256": "abc"},
    }
    return record, rules


def test_accept_heldout_rejects_placeholder_multiplicity_and_missing_ood_fields() -> None:
    record, rules = _valid_heldout_record_and_rules()
    passed, failures = _accept_record(record, rules)
    assert passed, failures

    placeholder = json.loads(json.dumps(record))
    placeholder["multiplicity"] = {
        "method": "holm",
        "family": "dataset_scenario_order",
        "holm_adjusted_p_value": 1.0,
    }
    passed, failures = _accept_record(placeholder, rules)
    assert not passed
    assert any("paired_hierarchical_noninferiority_bootstrap" in msg for msg in failures)

    for missing_field in (
        "updated_ood_count",
        "accepted_ood_count",
        "ood_cache_occupancy",
        "positive_cache_ood_size",
        "negative_cache_ood_size",
    ):
        broken = json.loads(json.dumps(record))
        del broken["metrics"][missing_field]
        passed, failures = _accept_record(broken, rules)
        assert not passed
        assert any(missing_field in msg for msg in failures)


def test_accept_heldout_rejects_bad_observations_sha256(tmp_path: Path) -> None:
    receipts_root = tmp_path / "results" / "heldout_matrix" / "run1"
    receipt_dir = receipts_root / "eurosat" / "clean_random_seed41_gated"
    receipt_dir.mkdir(parents=True)
    calib_path = receipts_root / "eurosat" / "calibration_seed41.json"
    calib_path.write_text('{"ok": true}\n', encoding="utf-8")
    obs_path = receipt_dir / "observations.npz"
    np.savez_compressed(
        obs_path,
        stream_indices=np.array([0, 1], dtype=np.int64),
        stream_item_ids=np.array([0, 1], dtype=np.int64),
        dataset_item_ids=np.array([10, 11], dtype=np.int64),
        item_source=np.array([0, 0], dtype=np.int8),
        known_targets=np.array([0, 1], dtype=np.int16),
        ood_labels=np.array([0, 0], dtype=np.int8),
        ood_scores=np.array([0.1, 0.2], dtype=np.float32),
        base_known_probabilities=np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32),
        known_probabilities=np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32),
        action_adapt=np.array([1, 1], dtype=np.int8),
        action_updated=np.array([1, 1], dtype=np.int8),
        action_prediction_change=np.array([0, 0], dtype=np.int8),
        action_inference_adapted=np.array([1, 1], dtype=np.int8),
    )
    lock = {
        "provenance": {
            "lock_sha256": "lock_sha",
            "parent_lock_sha256": "parent_sha",
            "config_sha256": "cfg_sha",
            "code_sha256": "code_sha",
        }
    }
    record, _ = _valid_heldout_record_and_rules()
    record["_path"] = str(receipt_dir / "receipt.json")
    record["known_samples"] = 2
    record["ood_samples"] = 0
    record["total_samples"] = 2
    record["threshold_artifact"] = calib_path.relative_to(tmp_path).as_posix()
    record["threshold_artifact_sha256"] = file_sha256(calib_path)
    record["source_calibration"] = {
        "target_overlap_count": 0,
        "features_sha256": "feat_sha",
        "feature_shape": [10, 512],
    }
    record["provenance"] = {
        "lock_sha256": "lock_sha",
        "parent_lock_sha256": "parent_sha",
        "config_sha256": "cfg_sha",
        "code_sha256": "code_sha",
        "git_dirty": False,
        "git_revision": "deadbeef",
        "observations_file": "observations.npz",
        "observations_sha256": file_sha256(obs_path),
    }

    failures, revision = _validate_receipt_provenance_and_artifacts(
        record, root=tmp_path, receipts_root=receipts_root, lock=lock
    )
    assert failures == []
    assert revision == "deadbeef"

    record["provenance"]["observations_sha256"] = "0" * 64
    failures, _ = _validate_receipt_provenance_and_artifacts(
        record, root=tmp_path, receipts_root=receipts_root, lock=lock
    )
    assert any("observations_sha256 mismatch" in msg for msg in failures)
