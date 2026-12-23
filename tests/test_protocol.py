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
from rctta.provenance import loaded_yaml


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
    verify_heldout_lock(
        heldout,
        root=root,
        parent_lock=parent,
        parent_lock_path=Path("configs/evaluation_lock.yaml"),
    )
