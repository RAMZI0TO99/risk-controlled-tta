"""Fail-closed audit for the bounded v0.4 development receipts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rctta.provenance import file_sha256, git_revision, loaded_yaml
from rctta.v04_protocol import verify_v04_protocol_lock


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipts-root", type=Path, required=True)
    parser.add_argument(
        "--protocol-lock", type=Path, default=Path("configs/v0.4.0_protocol_lock.yaml")
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "status": "PASS" if passed else "FAIL", "detail": detail})


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object at {path}")
    return value


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1].resolve()
    receipts_root = args.receipts_root if args.receipts_root.is_absolute() else root / args.receipts_root
    lock_path = args.protocol_lock if args.protocol_lock.is_absolute() else root / args.protocol_lock
    lock = loaded_yaml(lock_path)
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        verify_v04_protocol_lock(lock, root=root, lock_path=lock_path)
        _check(checks, "protocol_lock", True, "prepared v0.4 lock and all bound inputs verify")
    except (OSError, TypeError, ValueError, KeyError) as error:  # pragma: no cover - exercised by tamper checks
        _check(checks, "protocol_lock", False, str(error))
        errors.append(f"protocol lock: {error}")

    receipt_paths = sorted((receipts_root / "receipts").glob("*.json"))
    records: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    for path in receipt_paths:
        try:
            record = _read_json(path)
            record["_path"] = path
            records.append(record)
        except (OSError, TypeError, ValueError, KeyError) as error:
            parse_errors.append(f"{path}: {error}")
    _check(checks, "receipt_json_parse", not parse_errors, f"parsed {len(records)} receipt files")
    errors.extend(parse_errors)

    run_manifest_path = receipts_root / "run_manifest.json"
    try:
        run_manifest = _read_json(run_manifest_path)
        _check(checks, "run_manifest_parse", True, "run manifest is valid JSON")
    except (OSError, TypeError, ValueError, KeyError) as error:
        run_manifest = {}
        _check(checks, "run_manifest_parse", False, str(error))
        errors.append(f"run manifest: {error}")

    summary_path = receipts_root / "summary.csv"
    summary_errors: list[str] = []
    try:
        with summary_path.open(newline="", encoding="utf-8") as handle:
            summary_rows = list(csv.DictReader(handle))
        required_summary_fields = {
            "method",
            "scenario",
            "contamination",
            "ood_source",
            "stream_order",
            "seed",
            "accuracy",
            "updated_ood_count",
            "accepted_ood_count",
        }
        actual_fields = set(summary_rows[0]) if summary_rows else set()
        if not required_summary_fields.issubset(actual_fields):
            summary_errors.append(
                f"summary.csv is missing fields {sorted(required_summary_fields - actual_fields)}"
            )
    except (OSError, csv.Error, ValueError) as error:
        summary_rows = []
        summary_errors.append(str(error))
    _check(
        checks,
        "summary_completeness",
        not summary_errors and len(summary_rows) == len(records),
        f"summary rows={len(summary_rows)}, receipt rows={len(records)}",
    )
    errors.extend(summary_errors)
    if len(summary_rows) != len(records):
        errors.append("summary.csv row count does not match receipt count")

    expected_seeds = tuple(int(seed) for seed in run_manifest.get("seeds", [17, 23]))
    expected_orders = tuple(str(order) for order in run_manifest.get("orders", ["random", "dirichlet"]))
    development_scenarios = tuple(str(item) for item in run_manifest.get("scenarios", ["clean"]))
    expected_methods = ("frozen", "gated")
    expected_count = (
        len(expected_seeds)
        * len(expected_orders)
        * len(development_scenarios)
        * (1 + 3 * 3)
        * len(expected_methods)
    )
    _check(
        checks,
        "receipt_count",
        len(records) == expected_count,
        f"found {len(records)} receipts, expected {expected_count}",
    )
    if len(records) != expected_count:
        errors.append(f"receipt count {len(records)} != {expected_count}")

    keys: list[tuple[str, str, str, int]] = []
    schema_errors: list[str] = []
    provenance_values: set[tuple[str, str, bool | None]] = set()
    target_sets: set[tuple[str, ...]] = set()
    gated_records: list[dict[str, Any]] = []
    safety_errors: list[str] = []
    selection_errors: list[str] = []
    for record in records:
        path = record["_path"]
        key = (
            str(record.get("method")),
            str(record.get("scenario")),
            str(record.get("contamination")),
            str(record.get("ood_source")),
            str(record.get("stream_order")),
            int(record.get("seed", -1)),
        )
        keys.append(key)
        required = ("schema_version", "evaluation_phase", "protocol_cycle", "dataset", "method", "scenario", "stream_order", "seed", "metrics", "actions", "provenance", "stream_item_ids")
        missing = [field for field in required if field not in record]
        if missing:
            schema_errors.append(f"{path}: missing {missing}")
        if record.get("schema_version") != 1 or record.get("evaluation_phase") != "development":
            schema_errors.append(f"{path}: invalid schema or evaluation phase")
        if record.get("protocol_cycle") != "v0.4.0" or record.get("dataset") != "cifar100":
            schema_errors.append(f"{path}: invalid protocol cycle or dataset")
        provenance = record.get("provenance", {})
        provenance_values.add(
            (
                str(provenance.get("git_revision")),
                str(provenance.get("lock_sha256")),
                provenance.get("git_dirty"),
            )
        )
        item_ids = tuple(str(item) for item in record.get("stream_item_ids", []))
        known_ids = tuple(sorted(item for item in item_ids if item.startswith("cifar100:")))
        target_sets.add(known_ids)
        if len(item_ids) != len(set(item_ids)):
            schema_errors.append(f"{path}: stream item IDs are duplicated")
        if record.get("method") == "gated":
            gated_records.append(record)
            actions = record.get("actions", {})
            for field in ("updated_ood_count", "accepted_ood_count", "ood_cache_occupancy"):
                if int(actions.get(field, -1)) != 0:
                    safety_errors.append(f"{path}: {field}={actions.get(field)}")
        selection = record.get("selection_manifest")
        if record.get("contamination") == "clean":
            if selection is not None or int(record.get("ood_count", -1)) != 0:
                selection_errors.append(f"{path}: clean row has OOD selection data")
        else:
            if not isinstance(selection, dict):
                selection_errors.append(f"{path}: OOD row has no selection manifest")
                continue
            selection_path = (receipts_root / str(selection.get("path", ""))).resolve()
            if not selection_path.is_relative_to(receipts_root.resolve()) or not selection_path.exists():
                selection_errors.append(f"{path}: selection manifest is missing or escapes output")
                continue
            if file_sha256(selection_path) != selection.get("sha256"):
                selection_errors.append(f"{path}: selection manifest file hash mismatch")
                continue
            selected = _read_json(selection_path)
            if selected.get("manifest_sha256") != selection.get("manifest_sha256"):
                selection_errors.append(f"{path}: selection manifest canonical hash mismatch")
            if len(selected.get("selected_indices", [])) != int(record.get("ood_count", -1)):
                selection_errors.append(f"{path}: OOD count does not match selected indices")
            contamination = str(record.get("contamination", ""))
            if not contamination.startswith("ood_"):
                selection_errors.append(f"{path}: invalid contamination label {contamination}")
                continue
            level = int(contamination.removeprefix("ood_")) / 100.0
            required = math.ceil(level / (1.0 - level) * int(record["known_count"]))
            if len(selected.get("selected_indices", [])) != required:
                selection_errors.append(f"{path}: OOD count does not match contamination formula")

    duplicate_keys = len(keys) != len(set(keys))
    _check(checks, "receipt_schema", not schema_errors, f"schema checks with {len(schema_errors)} errors")
    _check(checks, "receipt_identity", not duplicate_keys, f"unique receipt keys={len(set(keys))}")
    _check(checks, "receipt_provenance_consistency", len(provenance_values) == 1, f"provenance tuples={len(provenance_values)}")
    _check(checks, "fixed_target_split", len(target_sets) == 1, f"unique known target ID sets={len(target_sets)}")
    _check(checks, "ood_selection_manifests", not selection_errors, f"selection errors={len(selection_errors)}")
    _check(checks, "gated_ood_safety", not safety_errors, f"gated safety errors={len(safety_errors)}")
    errors.extend(schema_errors + selection_errors + safety_errors)

    if provenance_values:
        revision, lock_sha, dirty = next(iter(provenance_values))
        current_revision = git_revision(root)
        _check(checks, "git_revision_current", revision == current_revision, f"receipt={revision}, current={current_revision}")
        _check(checks, "git_clean", dirty is False, f"git_dirty={dirty}")
        _check(checks, "receipt_lock_binding", lock_sha == lock.get("provenance", {}).get("lock_sha256"), f"receipt lock={lock_sha}")
        if revision != current_revision:
            errors.append("receipt git revision does not match current checkout")
        if dirty is not False:
            errors.append("receipts were generated from a dirty checkout")
        if lock_sha != lock.get("provenance", {}).get("lock_sha256"):
            errors.append("receipt lock hash does not match current v0.4 lock")

    finite_errors: list[str] = []
    for record in records:
        for field, value in record.get("metrics", {}).items():
            if isinstance(value, (int, float)) and not np.isfinite(float(value)):
                finite_errors.append(f"{record.get('_path')}: metric {field} is not finite")
    _check(checks, "finite_metrics", not finite_errors, f"non-finite metric values={len(finite_errors)}")
    errors.extend(finite_errors)

    no_change_rows = sum(
        1 for record in gated_records if float(record.get("actions", {}).get("known_prediction_change_rate", 0.0)) == 0.0
    )
    safe_rejection_rows = sum(
        1
        for record in gated_records
        if int(record.get("actions", {}).get("accepted_ood_count", -1)) == 0
        and int(record.get("actions", {}).get("updated_ood_count", -1)) == 0
    )
    _check(
        checks,
        "prediction_change_policy",
        no_change_rows == 0 or safe_rejection_rows == len(gated_records),
        f"gated no-change rows={no_change_rows}, safe-rejection rows={safe_rejection_rows}",
    )

    passed = not errors and all(item["status"] == "PASS" for item in checks)
    audit = {
        "schema_version": 1,
        "status": "PASS" if passed else "FAIL",
        "receipts_root": str(receipts_root),
        "receipt_count": len(records),
        "expected_receipt_count": expected_count,
        "checks": checks,
        "errors": errors,
        "summary": {
            "gated_receipts": len(gated_records),
            "no_change_gated_rows": no_change_rows,
            "safe_rejection_gated_rows": safe_rejection_rows,
            "max_ood_updates": max(
                (int(record.get("actions", {}).get("updated_ood_count", 0)) for record in gated_records),
                default=0,
            ),
        },
    }
    output = args.output if args.output is not None else receipts_root / "receipt_audit.json"
    output = output if output.is_absolute() else root / output
    output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "receipt_count": len(records), "errors": len(errors)}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
