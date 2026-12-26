"""Audit v0.3 held-out receipts, pools, safety telemetry, and intervals."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from rctta.provenance import file_sha256, loaded_yaml
from rctta.v03_heldout import heldout_lock_hash, verify_v03_heldout_lock


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipts-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--paired-intervals", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/v0.3.0_heldout_lock.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/v0.3.0_bounded.yaml"))
    parser.add_argument("--parent-lock", type=Path, default=Path("configs/v0.3.0_protocol_lock.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str, count: int = 0) -> None:
    checks.append({"name": name, "status": "pass" if passed else "fail", "detail": detail, "count": int(count)})


def expected_scenarios(lock: dict[str, Any]) -> set[str]:
    heldout = lock["heldout"]
    return {str(value) for value in heldout["scenarios"]}


def receipt_key(record: dict[str, Any]) -> tuple[str, str, str, int, str]:
    return (
        str(record.get("dataset")),
        str(record.get("scenario")),
        str(record.get("stream_order")),
        int(record.get("seed")),
        str(record.get("method")),
    )


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    parent_path = args.parent_lock if args.parent_lock.is_absolute() else root / args.parent_lock
    receipts_root = args.receipts_root if args.receipts_root.is_absolute() else root / args.receipts_root
    summary_path = args.summary if args.summary.is_absolute() else root / args.summary
    intervals_path = args.paired_intervals if args.paired_intervals.is_absolute() else root / args.paired_intervals
    output_path = args.output if args.output.is_absolute() else root / args.output
    lock = loaded_yaml(lock_path)
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        verify_v03_heldout_lock(
            lock,
            root=root,
            lock_path=lock_path,
            parent_protocol_lock_path=parent_path,
            config_path=config_path,
        )
        lock_error = None
    except (OSError, TypeError, ValueError) as exc:
        lock_error = str(exc)
        errors.append(lock_error)
    add_check(checks, "heldout_lock_provenance", lock_error is None, "v0.3 held-out lock, parent lock, code, splits, prompts, and artifacts verify" if lock_error is None else lock_error, 0 if lock_error is None else 1)

    receipt_paths = sorted(receipts_root.rglob("receipt.json")) if receipts_root.is_dir() else []
    records: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    for path in receipt_paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            record["_path"] = str(path)
            records.append(record)
        except (OSError, json.JSONDecodeError) as exc:
            parse_errors.append(f"{path}: {exc}")
    add_check(checks, "receipt_json_parse", not parse_errors, "all receipt JSON files parse" if not parse_errors else "; ".join(parse_errors[:3]), len(parse_errors))
    errors.extend(parse_errors)

    datasets = tuple(str(value) for value in lock["datasets"])
    orders = tuple(str(value) for value in lock["stream_orders"])
    seeds = tuple(int(value) for value in lock["seeds"])
    scenarios = expected_scenarios(lock)
    methods = tuple(str(value) for value in lock["methods"])
    expected = {
        (dataset, scenario, order, seed, method)
        for dataset in datasets
        for scenario in scenarios
        for order in orders
        for seed in seeds
        for method in methods
    }
    actual = [receipt_key(record) for record in records]
    actual_set = set(actual)
    missing = sorted(expected - actual_set)
    unexpected = sorted(actual_set - expected)
    duplicates = len(actual) - len(actual_set)
    complete = not missing and not unexpected and duplicates == 0 and len(records) == len(expected)
    add_check(checks, "receipt_completeness", complete, f"expected {len(expected)}, found {len(records)}, missing {len(missing)}, unexpected {len(unexpected)}, duplicates {duplicates}", len(missing) + len(unexpected) + duplicates)
    if not complete:
        errors.append(f"receipt completeness failed: missing={len(missing)} unexpected={len(unexpected)} duplicates={duplicates}")

    lock_hash = heldout_lock_hash(lock)
    provenance_errors: list[str] = []
    safety_errors: list[str] = []
    acceptance_failures: list[str] = []
    revisions: set[str] = set()
    for record in records:
        path = Path(record["_path"])
        provenance = record.get("provenance")
        if not isinstance(provenance, dict):
            provenance_errors.append(f"{path}: missing provenance")
            continue
        if provenance.get("lock_sha256") != lock_hash:
            provenance_errors.append(f"{path}: lock hash mismatch")
        if provenance.get("config_sha256") != lock["provenance"].get("config_sha256"):
            provenance_errors.append(f"{path}: config hash mismatch")
        if provenance.get("code_sha256") != lock["provenance"].get("code_sha256"):
            provenance_errors.append(f"{path}: code hash mismatch")
        if provenance.get("git_dirty") is not False:
            provenance_errors.append(f"{path}: git_dirty is not false")
        revision = provenance.get("git_revision")
        if isinstance(revision, str) and revision:
            revisions.add(revision)
        sidecar = path.parent / str(provenance.get("observations_file", ""))
        if not sidecar.is_file() or file_sha256(sidecar) != provenance.get("observations_sha256"):
            provenance_errors.append(f"{path}: observation sidecar hash mismatch")
        metrics = record.get("metrics", {})
        if int(metrics.get("updated_ood_count", -1)) != 0 or int(metrics.get("accepted_ood_count", -1)) != 0 or int(metrics.get("ood_cache_occupancy", -1)) != 0:
            safety_errors.append(f"{path}: OOD adaptation safety violation")
        if float(metrics.get("final_prototype_drift", 1e9)) > float(lock["acceptance"]["max_prototype_drift"]):
            safety_errors.append(f"{path}: prototype drift exceeds bound")
        checks_payload = record.get("acceptance_checks", {})
        if checks_payload.get("prediction_change_or_safe_rejection") is False:
            acceptance_failures.append(str(path))

    add_check(checks, "receipt_provenance", not provenance_errors, "all receipts match the held-out lock and observation hashes" if not provenance_errors else "; ".join(provenance_errors[:3]), len(provenance_errors))
    add_check(checks, "ood_update_safety", not safety_errors, "all OOD rows have zero updates, admissions, cache occupancy, and bounded drift" if not safety_errors else "; ".join(safety_errors[:3]), len(safety_errors))
    add_check(checks, "prediction_change_acceptance", not acceptance_failures, "all rows change predictions or prove safe rejection" if not acceptance_failures else f"{len(acceptance_failures)} rows did not meet change-or-safe-rejection", len(acceptance_failures))
    errors.extend(provenance_errors)
    errors.extend(safety_errors)
    if acceptance_failures:
        errors.append(f"prediction-change acceptance failed for {len(acceptance_failures)} rows")

    summary_errors: list[str] = []
    try:
        with summary_path.open(newline="", encoding="utf-8") as handle:
            summary_rows = list(csv.DictReader(handle))
        summary_keys = {
            (str(row.get("dataset")), str(row.get("scenario")), str(row.get("stream_order")), int(row.get("seed", -1)), str(row.get("method")))
            for row in summary_rows
        }
        if len(summary_rows) != len(expected) or summary_keys != expected:
            summary_errors.append(f"summary has {len(summary_rows)} rows and {len(summary_keys & expected)} expected keys")
    except (OSError, ValueError, TypeError) as exc:
        summary_errors.append(str(exc))
    add_check(checks, "summary_completeness", not summary_errors, "summary.csv matches the locked receipt key set" if not summary_errors else "; ".join(summary_errors), len(summary_errors))
    errors.extend(summary_errors)

    interval_errors: list[str] = []
    try:
        intervals = json.loads(intervals_path.read_text(encoding="utf-8"))
        expected_intervals = len(datasets) * len(scenarios) * len(orders) * 3
        if not isinstance(intervals, list) or len(intervals) != expected_intervals:
            interval_errors.append(f"expected {expected_intervals} paired intervals, found {len(intervals) if isinstance(intervals, list) else 'invalid'}")
        else:
            for item in intervals:
                if int(item.get("n_pairs", -1)) != len(seeds):
                    interval_errors.append("paired interval n_pairs does not match five locked seeds")
                    break
                for field in ("mean_difference", "ci_lower", "ci_upper", "p_value", "holm_adjusted_p_value"):
                    if not np.isfinite(float(item.get(field))):
                        interval_errors.append(f"paired interval field is not finite: {field}")
                        break
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        interval_errors.append(str(exc))
    add_check(checks, "paired_intervals", not interval_errors, "paired confidence intervals cover every locked family and seed" if not interval_errors else "; ".join(interval_errors[:3]), len(interval_errors))
    errors.extend(interval_errors)

    status = "pass" if not errors else "fail"
    report = {
        "status": status,
        "lock": str(lock_path),
        "lock_sha256": lock_hash,
        "receipts_root": str(receipts_root),
        "receipt_count": len(records),
        "expected_receipt_count": len(expected),
        "paired_interval_count": len(json.loads(intervals_path.read_text(encoding="utf-8"))) if intervals_path.is_file() else 0,
        "checks": checks,
        "errors": errors,
        "git_revisions": sorted(revisions),
        "prediction_change_failure_count": len(acceptance_failures),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path = output_path.with_suffix(".md")
    markdown_path.write_text(
        "# v0.3 held-out audit\n\n"
        f"Status: **{status.upper()}**\n\n"
        f"Receipts: `{len(records)}/{len(expected)}`\n\n"
        f"Paired intervals: `{report['paired_interval_count']}`\n\n"
        + "\n".join(f"- **{item['status'].upper()}** `{item['name']}` — {item['detail']}" for item in checks)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": status, "receipt_count": len(records), "expected_receipt_count": len(expected), "checks": len(checks), "errors": len(errors)}, sort_keys=True))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
