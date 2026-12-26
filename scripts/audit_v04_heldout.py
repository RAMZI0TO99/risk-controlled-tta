"""Audit v0.4 held-out receipts after the lock is explicitly opened."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rctta.provenance import loaded_yaml
from rctta.v04_heldout import verify_v04_heldout_lock


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipts-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/v0.4.0_heldout_lock.yaml"))
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object at {path}")
    return value


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1].resolve()
    receipts_root = args.receipts_root if args.receipts_root.is_absolute() else root / args.receipts_root
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    lock = loaded_yaml(lock_path)
    verify_v04_heldout_lock(lock, root=root, lock_path=lock_path, require_locked=True)
    receipt_paths = sorted((receipts_root / "receipts").glob("*.json"))
    records = [_read_json(path) for path in receipt_paths]
    errors: list[str] = []
    if not records:
        errors.append("no held-out receipts were found")
    revisions = {str(record.get("provenance", {}).get("git_revision")) for record in records}
    if len(revisions) != 1:
        errors.append(f"receipt revisions are inconsistent: {sorted(revisions)}")
    for path, record in zip(receipt_paths, records, strict=True):
        if record.get("evaluation_phase") != "held_out":
            errors.append(f"{path}: invalid evaluation phase")
        if record.get("provenance", {}).get("lock_sha256") != lock["provenance"]["lock_sha256"]:
            errors.append(f"{path}: held-out lock hash mismatch")
        if record.get("method") == "gated":
            metrics = record.get("metrics", {})
            for field in ("updated_ood_count", "accepted_ood_count", "ood_cache_occupancy"):
                if int(metrics.get(field, -1)) != 0:
                    errors.append(f"{path}: {field}={metrics.get(field)}")
    audit = {"schema_version": 1, "status": "PASS" if not errors else "FAIL", "receipt_count": len(records), "errors": errors}
    output = receipts_root / "heldout_audit.json"
    output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
