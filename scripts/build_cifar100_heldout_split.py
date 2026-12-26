"""Build the disjoint CIFAR-100 held-out target manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rctta.provenance import canonical_hash, file_sha256


def build_heldout_manifest(parent_path: Path, output_path: Path) -> str:
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    if not isinstance(parent, dict):
        raise TypeError("parent split manifest must be a JSON object")
    expected_parent_hash = parent.get("manifest_sha256")
    parent_without_hash = dict(parent)
    parent_without_hash.pop("manifest_sha256", None)
    if expected_parent_hash != canonical_hash(parent_without_hash):
        raise ValueError("parent CIFAR-100 split manifest hash does not match")
    calibration = {int(index) for index in parent.get("calibration_indices", [])}
    development_target = {int(index) for index in parent.get("target_indices", [])}
    heldout_indices = [int(index) for index in parent.get("unused_indices", [])]
    heldout = set(heldout_indices)
    if calibration & heldout:
        raise ValueError("held-out indices overlap calibration indices")
    if development_target & heldout:
        raise ValueError("held-out indices overlap development target indices")
    if len(heldout) != len(heldout_indices):
        raise ValueError("held-out indices are duplicated")
    payload: dict[str, Any] = {
        "schema_version": 1,
        "dataset": "cifar100",
        "role": "heldout_target",
        "parent_manifest": "configs/splits/cifar100_split.json",
        "parent_manifest_sha256": str(expected_parent_hash),
        "parent_file_sha256": file_sha256(parent_path),
        "labels_sha256": str(parent.get("labels_sha256")),
        "heldout_indices": heldout_indices,
        "heldout_count": len(heldout_indices),
        "calibration_overlap_count": len(calibration & heldout),
        "development_target_overlap_count": len(development_target & heldout),
    }
    payload["manifest_sha256"] = canonical_hash(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing != payload:
            raise FileExistsError(f"refusing to replace existing held-out manifest: {output_path}")
    else:
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\r\n")
    return str(payload["manifest_sha256"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parent", type=Path, default=Path("configs/splits/cifar100_split.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("configs/splits/cifar100_heldout_split.json")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(build_heldout_manifest(args.parent, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
