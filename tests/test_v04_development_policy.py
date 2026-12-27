"""Regression tests for the read-only development evidence replay."""

import json

import pytest

from rctta.provenance import canonical_hash, loaded_yaml
from scripts import replay_v04_development_policy as policy


def test_replay_detects_individual_receipt_tampering(tmp_path, monkeypatch):
    lock = loaded_yaml(policy.ROOT / "configs/v0.4.0_heldout_lock.yaml")
    lock.update(seeds=[17], stream_orders=["random"])
    lock["heldout"].update(scenarios=["clean"], ood_sources=[])
    parent = "9d7f9d34b9fc613b955e29ed0f2d5f6ea0237774a70ec394165f4ede3a981279"
    rows = [
        {
            "method": method,
            "dataset": "cifar100",
            "scenario": "clean",
            "evaluation_phase": "development",
            "contamination": "clean",
            "seed": 17,
            "stream_order": "random",
            "stream_item_ids": ["cifar100:1"],
            "provenance": {
                "git_revision": policy.REVISION,
                "git_dirty": False,
                "lock_sha256": parent,
            },
        }
        for method in ("frozen", "gated")
    ]
    monkeypatch.setattr(policy, "DIGEST", canonical_hash(rows))
    manifest = {
        "evaluation_phase": "development",
        "status": "pass",
        "protocol_lock_sha256": parent,
        "receipt_count": 2,
        "receipt_digest": policy.DIGEST,
    }
    (tmp_path / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
    directory = tmp_path / "receipts"
    directory.mkdir()
    for row in rows:
        (directory / f"{row['method']}.json").write_text(json.dumps(row), encoding="utf-8")
    assert policy._verified_rows(tmp_path, lock) == rows
    rows[1]["stream_item_ids"] = ["cifar100:2"]
    (directory / "gated.json").write_text(json.dumps(rows[1]), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt or provenance mismatch"):
        policy._verified_rows(tmp_path, lock)
