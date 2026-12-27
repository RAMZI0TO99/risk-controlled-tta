"""Apply the prepared change rule to the archived bounded development run, read-only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rctta.protocol import prediction_change_acceptance
from rctta.provenance import canonical_hash, loaded_yaml
from rctta.v04_heldout import verify_v04_heldout_lock

if __package__:
    from .audit_v04_heldout import _expected_keys, _receipt_key
else:
    from audit_v04_heldout import _expected_keys, _receipt_key

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/dev_matrix/v0.4_corruption_cifar100"
REVISION = "b71e06763db9f39fd0c4cb947648ad8b99683829"
DIGEST = "dbda88d3b20ca12f4e2ec3700f7d372fadc3a344b1730f4971ced604800100b5"


def _verified_rows(directory: Path, lock: dict) -> list[dict]:
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    parent = lock["parent_protocol_lock"]["canonical_lock_sha256"]
    expected = _expected_keys(lock)
    if (
        manifest["evaluation_phase"] != "development"
        or manifest["status"] != "pass"
        or manifest["protocol_lock_sha256"] != parent
        or manifest["receipt_count"] != len(expected)
        or manifest["receipt_digest"] != DIGEST
        or canonical_hash(rows) != DIGEST
    ):
        raise ValueError("development manifest or summary differs from the archived run")
    if len(rows) != len(expected) or {_receipt_key(row) for row in rows} != set(expected):
        raise ValueError("development matrix is incomplete or has duplicate keys")
    receipts = {}
    for path in (directory / "receipts").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = _receipt_key(record)
        if key in receipts:
            raise ValueError(f"duplicate receipt at {path}")
        receipts[key] = record
    if len(receipts) != len(expected):
        raise ValueError("incorrect development receipt count")
    for row in rows:
        key = _receipt_key(row)
        provenance = row["provenance"]
        if (
            row["evaluation_phase"] != "development"
            or provenance["git_dirty"] is not False
            or provenance["git_revision"] != REVISION
            or provenance["lock_sha256"] != parent
            or canonical_hash(receipts.get(key)) != canonical_hash(row)
        ):
            raise ValueError(f"development receipt or provenance mismatch for {key}")
        frozen = receipts[(*key[:-1], "frozen")]
        if row["stream_item_ids"] != frozen["stream_item_ids"]:
            raise ValueError(f"mismatched paired stream for {key}")
    return rows


def replay(rows: list[dict], rules: dict) -> dict:
    gated = [row for row in rows if row["method"] == "gated"]
    failures = Counter()
    for row in gated:
        metrics = row["metrics"]
        passed, _ = prediction_change_acceptance(metrics, rules)
        if not passed:
            failures["with_ood" if metrics["ood_samples"] else "without_ood"] += 1
    safety = ("accepted_ood_count", "updated_ood_count", "ood_cache_occupancy")
    unsafe = sum(any(row["metrics"][field] != 0 for field in safety) for row in gated)
    return {
        "decision": "NO_GO" if failures or unsafe or not gated else "CHECKS_PASSED",
        "receipt_count": len(rows),
        "gated_rows": len(gated),
        "change_rule_passed": len(gated) - failures.total(),
        "change_rule_failed": failures.total(),
        "failures_with_ood": failures["with_ood"],
        "failures_without_ood": failures["without_ood"],
        "ood_safety_violations": unsafe,
        "known_update_rows": sum(row["metrics"]["updated_known_count"] > 0 for row in gated),
        "known_change_rows": sum(
            row["metrics"]["known_prediction_change_rate"] > 0 for row in gated
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts-root", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    path = ROOT / "configs/v0.4.0_heldout_lock.yaml"
    try:
        lock = loaded_yaml(path)
        verify_v04_heldout_lock(lock, root=ROOT, lock_path=path, verify_external_inputs=False)
        rows = _verified_rows(args.receipts_root, lock)
        report = replay(rows, lock["acceptance"])
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as error:
        print(json.dumps({"decision": "INVALID_INPUT", "error": str(error)}))
        return 2
    report.update(
        evaluation_phase="development",
        receipt_digest=DIGEST,
        policy_lock_sha256=lock["provenance"]["lock_sha256"],
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if report["decision"] == "NO_GO" else 0


if __name__ == "__main__":
    raise SystemExit(main())
