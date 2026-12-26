from __future__ import annotations

import numpy as np

from scripts.run_v04_bounded_matrix import _selection_indices, _selection_manifest


def test_v04_selection_is_deterministic_and_matches_contamination_formula() -> None:
    first = _selection_indices(10_000, 128, 0.20, 17, 32)
    second = _selection_indices(10_000, 128, 0.20, 17, 32)
    assert np.array_equal(first, second)
    assert len(first) == 32
    assert len(np.unique(first)) == len(first)


def test_v04_selection_manifest_binds_source_and_indices() -> None:
    source_manifest = {
        "sources": [
            {
                "dataset": "cifar10",
                "source_count": 10_000,
                "source_labels_sha256": "labels",
            }
        ]
    }
    indices = np.asarray([1, 3, 5], dtype=np.int64)
    manifest = _selection_manifest(
        source_manifest=source_manifest,
        source_name="cifar10",
        known_count=20,
        level=0.20,
        seed=23,
        indices=indices,
    )
    assert manifest["source_dataset"] == "cifar10"
    assert manifest["selected_indices"] == [1, 3, 5]
    assert len(manifest["manifest_sha256"]) == 64
