from __future__ import annotations

import json
from pathlib import Path

from scripts.build_cifar100_heldout_split import build_heldout_manifest


def test_heldout_split_is_disjoint_and_deterministic(tmp_path: Path) -> None:
    parent = {
        "dataset": "cifar100",
        "calibration_indices": [0, 1],
        "target_indices": [2, 3],
        "unused_indices": [4, 5, 6],
    }
    from rctta.provenance import canonical_hash

    parent["manifest_sha256"] = canonical_hash(parent)
    parent_path = tmp_path / "cifar100_split.json"
    parent_path.write_text(json.dumps(parent) + "\n", encoding="utf-8")
    output = tmp_path / "cifar100_heldout_split.json"
    first_hash = build_heldout_manifest(parent_path, output)
    first = json.loads(output.read_text(encoding="utf-8"))
    second_hash = build_heldout_manifest(parent_path, output)
    assert first_hash == second_hash == first["manifest_sha256"]
    assert first["heldout_indices"] == [4, 5, 6]
    assert first["calibration_overlap_count"] == 0
    assert first["development_target_overlap_count"] == 0
