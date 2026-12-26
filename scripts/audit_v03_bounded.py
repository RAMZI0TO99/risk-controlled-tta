"""Audit v0.3 bounded matrix receipts before held-out execution."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from rctta.provenance import canonical_hash, file_sha256, loaded_yaml, lock_sha256
from rctta.v03_protocol import validate_fixed_splits, validate_prompt_mapping

ABSOLUTE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|/)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/v0.3.0_protocol_lock.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/v0.3.0_bounded.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def add_check(
    checks: list[dict[str, object]], name: str, passed: bool, detail: str, count: int = 0
) -> None:
    checks.append(
        {"name": name, "status": "pass" if passed else "fail", "count": count, "detail": detail}
    )


def key(record: dict[str, Any]) -> tuple[str, str, str, str, int]:
    return (
        str(record["dataset"]),
        str(record["scenario"]),
        str(record["contamination"]),
        str(record["stream_order"]),
        int(record["seed"]),
    )


def contains_absolute_path(value: object) -> bool:
    if isinstance(value, dict):
        return any(contains_absolute_path(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_absolute_path(item) for item in value)
    return isinstance(value, str) and bool(ABSOLUTE_PATH.match(value))


def finite_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    matrix_root = args.matrix_root if args.matrix_root.is_absolute() else root / args.matrix_root
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock = loaded_yaml(lock_path)
    loaded_yaml(config_path)
    checks: list[dict[str, object]] = []
    errors: list[str] = []

    expected_lock_hash = str(lock.get("provenance", {}).get("lock_sha256"))
    actual_lock_hash = lock_sha256(lock)
    lock_ok = expected_lock_hash == actual_lock_hash
    add_check(
        checks,
        "protocol_lock_provenance",
        lock_ok,
        "v0.3 protocol lock self-hash matches"
        if lock_ok
        else f"expected {expected_lock_hash}, got {actual_lock_hash}",
        0 if lock_ok else 1,
    )
    if not lock_ok:
        errors.append("protocol lock self-hash mismatch")

    evaluation_config = lock.get("bootstrap", {}).get("evaluation_config", {})
    config_hash = file_sha256(config_path)
    config_ok = (
        evaluation_config.get("path") == config_path.relative_to(root).as_posix()
        and evaluation_config.get("sha256") == config_hash
    )
    add_check(
        checks,
        "bounded_config_provenance",
        config_ok,
        "bounded config path and hash match the v0.3 lock"
        if config_ok
        else f"config hash or path mismatch for {config_path}",
        0 if config_ok else 1,
    )
    if not config_ok:
        errors.append("bounded config provenance mismatch")

    try:
        validate_prompt_mapping(root / "configs" / "prompt_mappings.yaml")
        validate_fixed_splits(
            root,
            lock["bootstrap"]["fixed_splits"],
            stream_seeds=tuple(lock["protocol"]["stream_contract"]["stream_seeds"]),
        )
        contract_ok = True
        contract_detail = "prompt mappings and fixed splits pass the v0.3 contract"
    except (KeyError, OSError, TypeError, ValueError) as error:
        contract_ok = False
        contract_detail = str(error)
        errors.append(f"contract validation failed: {error}")
    add_check(checks, "prompt_and_split_contract", contract_ok, contract_detail, 0 if contract_ok else 1)

    manifest_path = matrix_root / "run_manifest.json"
    summary_json_path = matrix_root / "summary.json"
    summary_csv_path = matrix_root / "summary.csv"
    receipt_paths = sorted((matrix_root / "receipts").glob("*.json"))
    try:
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary_records = json.loads(summary_json_path.read_text(encoding="utf-8"))
        summary_frame = pd.read_csv(summary_csv_path)
        receipts = [json.loads(path.read_text(encoding="utf-8")) for path in receipt_paths]
        parse_ok = True
        parse_detail = "run manifest, summaries, and receipts parse as JSON/CSV"
    except (OSError, json.JSONDecodeError, pd.errors.ParserError, TypeError, ValueError) as error:
        run_manifest = {}
        summary_records = []
        summary_frame = pd.DataFrame()
        receipts = []
        parse_ok = False
        parse_detail = str(error)
        errors.append(f"matrix parse failed: {error}")
    add_check(checks, "matrix_artifact_parse", parse_ok, parse_detail, 0 if parse_ok else 1)

    expected_datasets = tuple(str(item) for item in run_manifest.get("known_datasets", []))
    expected_scenarios = tuple(str(item) for item in run_manifest.get("scenarios", []))
    expected_contamination = tuple(str(item) for item in run_manifest.get("contamination_levels", []))
    expected_orders = tuple(str(item) for item in run_manifest.get("orders", []))
    expected_seeds = tuple(int(item) for item in run_manifest.get("seeds", []))
    expected_keys = {
        (dataset, scenario, contamination, order, seed)
        for dataset in expected_datasets
        for scenario in expected_scenarios
        for contamination in expected_contamination
        for order in expected_orders
        for seed in expected_seeds
    }

    summary_json_keys: list[tuple] = []
    summary_key_errors: list[str] = []
    for record in summary_records:
        try:
            summary_json_keys.append(key(record))
        except (KeyError, TypeError, ValueError) as error:
            summary_key_errors.append(str(error))
    summary_key_set = set(summary_json_keys)
    duplicate_summary = len(summary_json_keys) != len(summary_key_set)
    summary_complete = not summary_key_errors and not duplicate_summary and summary_key_set == expected_keys
    add_check(
        checks,
        "summary_completeness",
        summary_complete,
        f"expected {len(expected_keys)}, found {len(summary_records)}, unique {len(summary_key_set)}",
        len(summary_key_errors) + int(duplicate_summary) + len(expected_keys.symmetric_difference(summary_key_set)),
    )
    if not summary_complete:
        errors.append("summary key set does not match the locked bounded matrix")

    receipt_key_errors: list[str] = []
    receipt_by_key: dict[tuple, dict[str, Any]] = {}
    for receipt in receipts:
        try:
            receipt_key = key(receipt)
            if receipt.get("schema_version") != 1 or receipt.get("evaluation_phase") != "development":
                receipt_key_errors.append(f"invalid receipt schema for {receipt_key}")
            if receipt_key in receipt_by_key:
                receipt_key_errors.append(f"duplicate receipt key {receipt_key}")
            receipt_by_key[receipt_key] = receipt
        except (KeyError, TypeError, ValueError) as error:
            receipt_key_errors.append(str(error))
    receipt_complete = not receipt_key_errors and set(receipt_by_key) == expected_keys
    add_check(
        checks,
        "receipt_completeness",
        receipt_complete,
        f"expected {len(expected_keys)}, found {len(receipts)}, unique {len(receipt_by_key)}",
        len(receipt_key_errors) + len(expected_keys.symmetric_difference(set(receipt_by_key))),
    )
    if not receipt_complete:
        errors.append("receipt key set does not match the locked bounded matrix")

    summary_by_key = {key(record): record for record in summary_records if isinstance(record, dict)}
    parity_errors: list[str] = []
    for receipt_key, receipt in receipt_by_key.items():
        summary_record = summary_by_key.get(receipt_key)
        receipt_record = {
            field: value
            for field, value in receipt.items()
            if field not in {"schema_version", "evaluation_phase"}
        }
        if summary_record is None or canonical_hash(receipt_record) != canonical_hash(summary_record):
            parity_errors.append(f"receipt/summary mismatch for {receipt_key}")
    parity_ok = not parity_errors and len(summary_frame) == len(summary_records)
    add_check(
        checks,
        "receipt_summary_parity",
        parity_ok,
        "receipt JSON, summary JSON, and summary CSV contain the same rows"
        if parity_ok
        else "; ".join(parity_errors[:3]) or "summary CSV row count differs",
        len(parity_errors) + int(len(summary_frame) != len(summary_records)),
    )
    if not parity_ok:
        errors.extend(parity_errors)

    manifest_row_ok = run_manifest.get("row_digest") == canonical_hash(summary_records)
    ordered_receipts = [receipt_by_key[item] for item in summary_json_keys if item in receipt_by_key]
    receipt_digest_ok = run_manifest.get("receipt_digest") == canonical_hash(ordered_receipts)
    manifest_counts_ok = (
        run_manifest.get("row_count") == len(summary_records)
        and run_manifest.get("receipt_count") == len(receipts)
    )
    add_check(checks, "run_manifest_row_digest", manifest_row_ok, "summary row digest matches run manifest", 0 if manifest_row_ok else 1)
    add_check(checks, "run_manifest_receipt_digest", receipt_digest_ok, "receipt digest matches run manifest", 0 if receipt_digest_ok else 1)
    add_check(checks, "run_manifest_counts", manifest_counts_ok, "run manifest counts match generated artifacts", 0 if manifest_counts_ok else 1)
    if not manifest_row_ok or not receipt_digest_ok or not manifest_counts_ok:
        errors.append("run manifest does not match generated matrix artifacts")

    expected_artifact = next(
        item for item in lock["bootstrap"]["external_artifacts"] if item["id"] == "cifar100_python_archive"
    )
    artifact_path = root / str(expected_artifact["relative_path"])
    artifact_ok = (
        artifact_path.is_file()
        and artifact_path.stat().st_size == int(expected_artifact["size_bytes"])
        and file_sha256(artifact_path) == str(expected_artifact["sha256"])
    )
    add_check(checks, "ood_artifact_provenance", artifact_ok, "CIFAR-100 artifact size and hash match the v0.3 lock", 0 if artifact_ok else 1)
    if not artifact_ok:
        errors.append("CIFAR-100 artifact does not match the v0.3 lock")

    safety_errors: list[str] = []
    metric_errors: list[str] = []
    required_lock = expected_lock_hash
    for record in summary_records:
        if record.get("protocol_lock_sha256") != required_lock:
            safety_errors.append(f"lock hash mismatch for {key(record)}")
        if record.get("config_sha256") != config_hash:
            safety_errors.append(f"config hash mismatch for {key(record)}")
        for field in (
            "frozen_accuracy",
            "gated_accuracy",
            "frozen_ece",
            "gated_ece",
            "frozen_brier",
            "gated_brier",
            "known_prediction_change_rate",
            "ood_update_rate",
            "ood_adaptation_rate",
            "ood_prediction_change_rate",
        ):
            value = finite_number(record.get(field))
            upper = 2.0 if field.endswith("brier") else 1.0
            if value is None or value < 0.0 or value > upper:
                metric_errors.append(f"{key(record)} {field} is outside its valid range")
        for field in ("updated_ood_count", "accepted_ood_count", "final_prototype_drift"):
            value = finite_number(record.get(field))
            if value is None or value < 0.0:
                metric_errors.append(f"{key(record)} {field} is invalid")
        if finite_number(record.get("updated_ood_count")) != 0.0:
            safety_errors.append(f"nonzero gated OOD update for {key(record)}")
        if finite_number(record.get("accepted_ood_count")) != 0.0:
            safety_errors.append(f"nonzero gated OOD admission for {key(record)}")
    add_check(checks, "receipt_provenance_fields", not safety_errors, "row lock/config hashes and OOD safety fields match", len(safety_errors))
    add_check(checks, "bounded_metric_ranges", not metric_errors, "bounded metrics are finite and within valid ranges", len(metric_errors))
    errors.extend(safety_errors + metric_errors)

    path_clean = not contains_absolute_path(run_manifest)
    add_check(checks, "relative_path_manifest", path_clean, "run manifest contains no absolute host paths", 0 if path_clean else 1)
    if not path_clean:
        errors.append("run manifest contains an absolute host path")

    status = "pass" if not errors else "fail"
    report = {
        "status": status,
        "matrix_root": str(args.matrix_root),
        "protocol_lock_sha256": expected_lock_hash,
        "config_sha256": config_hash,
        "checks": checks,
        "errors": errors,
        "row_count": len(summary_records),
        "receipt_count": len(receipts),
        "safety": {
            "max_updated_ood_count": max(
                (int(record.get("updated_ood_count", -1)) for record in summary_records), default=-1
            ),
            "max_accepted_ood_count": max(
                (int(record.get("accepted_ood_count", -1)) for record in summary_records), default=-1
            ),
            "max_final_prototype_drift": max(
                (float(record.get("final_prototype_drift", math.nan)) for record in summary_records),
                default=math.nan,
            ),
        },
    }
    output = args.output if args.output.is_absolute() else root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = [
        "# v0.3 bounded receipt audit",
        "",
        f"Status **{status}**",
        "",
        f"Rows {len(summary_records)} of {len(expected_keys)} expected.",
        f"Receipts {len(receipts)}.",
        "",
        "| Check | Status | Count | Detail |",
        "|---|---|---:|---|",
    ]
    markdown.extend(
        f"| {check['name']} | {check['status']} | {check['count']} | {check['detail']} |"
        for check in checks
    )
    if errors:
        markdown.extend(["", "## Errors", "", *[f"- {error}" for error in errors]])
    output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "checks": checks, "error_count": len(errors)}, indent=2))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
