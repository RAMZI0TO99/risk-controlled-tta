"""Regression tests for the read-only development evidence replay."""

import json

import pytest

from rctta.provenance import canonical_hash, loaded_yaml
from scripts import replay_v04_development_policy as policy


def test_no_ood_updates_alone_cannot_establish_safe_rejection():
    rules = loaded_yaml(policy.ROOT / "configs/v0.4.0_heldout_lock.yaml")["acceptance"]
    rejected = {
        "known_samples": 10,
        "ood_samples": 0,
        "known_prediction_change_rate": 0.0,
        "accepted_known_count": 0,
        "updated_known_count": 0,
        "rejected_known_count": 10,
        "accepted_ood_count": 0,
        "updated_ood_count": 0,
        "ood_cache_occupancy": 0,
    }
    metrics = [
        rejected,
        dict(rejected, ood_samples=2),
        dict(rejected, accepted_known_count=1, updated_known_count=1, rejected_known_count=9),
        dict(rejected, known_prediction_change_rate=0.1),
    ]
    report = policy.replay([{"method": "gated", "metrics": item} for item in metrics], rules)
    assert report["decision"] == "NO_GO"
    assert report["change_rule_passed"] == 2
    assert report["failures_with_ood"] == report["failures_without_ood"] == 1
    assert report["known_update_rows"] == report["known_change_rows"] == 1
    assert report["ood_safety_violations"] == 0


def test_replay_detects_individual_receipt_tampering(tmp_path, monkeypatch):
    lock = loaded_yaml(policy.ROOT / "configs/v0.4.0_heldout_lock.yaml")
    lock.update(seeds=[17], stream_orders=["random"])
    lock["heldout"].update(scenarios=["clean"], ood_sources=[])
    parent = lock["parent_protocol_lock"]["canonical_lock_sha256"]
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
