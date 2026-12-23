"""Audit locked stress receipts for completeness, consistency, and telemetry gaps."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from rctta.provenance import file_sha256, loaded_yaml, verify_lock_provenance
from rctta.stream_eval import GATED_ACTION_METRICS
from rctta.tta_vlm_adapter import TDA_TELEMETRY_FIELDS

METHOD_METRICS = (
    "accuracy",
    "macro_f1",
    "ece",
    "brier",
    "samples",
    "adaptation_rate",
    "update_rate",
    "final_prototype_drift",
    "prediction_change_rate",
    "positive_cache_size",
    "negative_cache_size",
    "elapsed_seconds",
    "peak_gpu_memory_mb",
)
ACTION_TELEMETRY_FIELDS = tuple(dict.fromkeys(GATED_ACTION_METRICS + TDA_TELEMETRY_FIELDS))
SUMMARY_COLUMNS = tuple(dict.fromkeys(METHOD_METRICS + ACTION_TELEMETRY_FIELDS + ("ood_auroc", "ood_fpr95")))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipts-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def expected_scenarios(lock: dict) -> set[str]:
    scenarios = {"clean"}
    scenarios.update(
        f"{corruption}_s{lock['stress_streams']['corruption_severity']}"
        for corruption in lock["stress_streams"]["corruptions"]
    )
    scenarios.update(
        f"ood_{int(level * 100):02d}" for level in lock["stress_streams"]["ood_contamination_levels"]
    )
    return scenarios


def receipt_key(record: dict) -> tuple[str, str, str, int, str]:
    return (
        str(record["dataset"]),
        str(record["scenario"]),
        str(record["stream_order"]),
        int(record["seed"]),
        str(record["method"]),
    )


def comparable_equal(left: object, right: object, tolerance: float = 1e-10) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, float) and np.isnan(left):
        return isinstance(right, float) and np.isnan(right)
    if isinstance(right, float) and np.isnan(right):
        return False
    try:
        return bool(np.isclose(float(left), float(right), atol=tolerance, rtol=tolerance))
    except (TypeError, ValueError):
        return left == right


def finite_or_none(value: object) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def add_check(
    checks: list[dict[str, object]], name: str, passed: bool, detail: str, count: int = 0
) -> None:
    checks.append({"name": name, "status": "pass" if passed else "fail", "count": count, "detail": detail})


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock = loaded_yaml(lock_path)
    try:
        verify_lock_provenance(lock, root=root, config_path=config_path)
        lock_provenance_error = None
    except (OSError, TypeError, ValueError) as error:
        lock_provenance_error = str(error)
    expected_datasets = set(lock["datasets"])
    expected_orders = set(lock["stream_orders"])
    locked_seeds = tuple(int(seed) for seed in lock["seeds"])
    locked_methods = set(lock["methods"])
    expected_scenarios_set = expected_scenarios(lock)
    expected_keys = {
        (dataset, scenario, order, seed, method)
        for dataset in expected_datasets
        for scenario in expected_scenarios_set
        for order in expected_orders
        for seed in locked_seeds
        for method in locked_methods
    }

    checks: list[dict[str, object]] = []
    findings: list[dict[str, str]] = []
    errors: list[str] = []
    add_check(
        checks,
        "evaluation_lock_provenance",
        lock_provenance_error is None,
        "Evaluation lock hashes match the config, split manifests, and protocol code"
        if lock_provenance_error is None
        else lock_provenance_error,
        0 if lock_provenance_error is None else 1,
    )
    if lock_provenance_error is not None:
        errors.append(f"Evaluation lock provenance: {lock_provenance_error}")
    receipt_paths = sorted(args.receipts_root.rglob("receipt.json"))
    records: list[dict] = []
    parse_errors: list[str] = []
    for path in receipt_paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            record["_path"] = str(path)
            records.append(record)
        except (OSError, json.JSONDecodeError) as error:
            parse_errors.append(f"{path}: {error}")
    add_check(
        checks,
        "receipt_json_parse",
        not parse_errors,
        "All receipt files contain valid JSON" if not parse_errors else "; ".join(parse_errors),
        len(parse_errors),
    )
    errors.extend(parse_errors)

    provenance_errors: list[str] = []
    run_ids: set[str] = set()
    lock_provenance = lock.get("provenance", {})
    receipt_revisions: set[str] = set()
    receipts_root_resolved = args.receipts_root.resolve()
    for record in records:
        path = Path(record.get("_path", "unknown"))
        provenance = record.get("provenance")
        if not isinstance(provenance, dict):
            provenance_errors.append(f"{path}: missing receipt provenance")
            continue
        run_id = record.get("run_id")
        if not run_id or record.get("evaluation_phase") != "development":
            provenance_errors.append(f"{path}: missing development run identity")
        else:
            run_ids.add(str(run_id))
        for field in ("lock_sha256", "config_sha256", "code_sha256", "split_manifests", "artifacts"):
            if provenance.get(field) != lock_provenance.get(field):
                provenance_errors.append(f"{path}: provenance.{field} differs from the lock")
        runtime = lock_provenance.get("runtime")
        if runtime is not None and provenance.get("runtime") != runtime:
            provenance_errors.append(f"{path}: provenance.runtime differs from the lock")
        if provenance.get("git_dirty") is not False:
            provenance_errors.append(f"{path}: provenance.git_dirty must be False")
        revision = provenance.get("git_revision")
        if isinstance(revision, str) and revision.strip() and revision.strip() != "unavailable":
            receipt_revisions.add(revision.strip())
        else:
            provenance_errors.append(f"{path}: missing or unavailable git_revision")
        source_calibration = record.get("source_calibration")
        if (
            not isinstance(source_calibration, dict)
            or int(source_calibration.get("target_overlap_count", -1)) != 0
            or not source_calibration.get("features_sha256")
            or not source_calibration.get("feature_shape")
        ):
            provenance_errors.append(f"{path}: missing disjoint source calibration provenance")
        threshold_artifact = record.get("threshold_artifact")
        threshold_hash = record.get("threshold_artifact_sha256")
        if not threshold_artifact or not threshold_hash:
            provenance_errors.append(f"{path}: missing threshold artifact provenance")
        else:
            threshold_path = (root / str(threshold_artifact)).resolve()
            if not threshold_path.is_relative_to(receipts_root_resolved):
                provenance_errors.append(f"{path}: threshold artifact escapes receipts root")
            else:
                try:
                    if file_sha256(threshold_path) != threshold_hash:
                        provenance_errors.append(f"{path}: threshold artifact hash mismatch")
                except OSError as error:
                    provenance_errors.append(f"{threshold_path}: {error}")
        observations_file = provenance.get("observations_file")
        observations_hash = provenance.get("observations_sha256")
        if not observations_file or not observations_hash:
            provenance_errors.append(f"{path}: missing observation sidecar provenance")
        else:
            observations_path = (path.parent / str(observations_file)).resolve()
            if not observations_path.is_relative_to(path.parent.resolve()):
                provenance_errors.append(f"{path}: observation sidecar escapes receipt directory")
            else:
                try:
                    if file_sha256(observations_path) != observations_hash:
                        provenance_errors.append(
                            f"{observations_path}: observation sidecar hash mismatch"
                        )
                except OSError as error:
                    provenance_errors.append(f"{observations_path}: {error}")
    if records and len(receipt_revisions) != 1:
        provenance_errors.append(
            f"Expected one consistent git_revision across receipts, found {sorted(receipt_revisions)}"
        )
    if len(run_ids) != 1:
        provenance_errors.append(f"Expected one immutable run_id, found {sorted(run_ids)}")
    add_check(
        checks,
        "receipt_provenance",
        not provenance_errors,
        "Receipt provenance and observation sidecar hashes match the evaluation lock"
        if not provenance_errors
        else "; ".join(provenance_errors[:5]),
        len(provenance_errors),
    )
    errors.extend(provenance_errors)

    keyed: dict[tuple[str, str, str, int, str], dict] = {}
    duplicate_keys: list[tuple] = []
    for record in records:
        try:
            key = receipt_key(record)
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"Invalid receipt identity in {record.get('_path')}: {error}")
            continue
        if key in keyed:
            duplicate_keys.append(key)
        keyed[key] = record
    missing_keys = sorted(expected_keys - set(keyed))
    unexpected_keys = sorted(set(keyed) - expected_keys)
    complete = not missing_keys and not unexpected_keys and not duplicate_keys
    add_check(
        checks,
        "locked_receipt_completeness",
        complete,
        f"expected {len(expected_keys)}, found {len(records)}, unique {len(keyed)}",
        len(missing_keys) + len(unexpected_keys) + len(duplicate_keys),
    )
    if not complete:
        errors.append(
            f"Receipt key mismatch missing={len(missing_keys)} unexpected={len(unexpected_keys)} "
            f"duplicates={len(duplicate_keys)}"
        )

    schema_errors: list[str] = []
    range_errors: list[str] = []
    for record in records:
        path = record.get("_path", "unknown")
        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            schema_errors.append(f"{path}: metrics is missing or not an object")
            continue
        for field in ("dataset", "scenario", "stream_order", "seed", "method", "base_known_metrics"):
            if field not in record:
                schema_errors.append(f"{path}: missing {field}")
        for field in ("accuracy", "macro_f1", "ece", "brier", "samples", "elapsed_seconds", "peak_gpu_memory_mb"):
            if field not in metrics or metrics[field] is None:
                schema_errors.append(f"{path}: missing or null metrics.{field}")
        method = record.get("method")
        required_method_fields = (
            ("adaptation_rate", "update_rate", "final_prototype_drift") + GATED_ACTION_METRICS
            if method == "gated"
            else ("positive_cache_size", "negative_cache_size", "prediction_change_rate")
            + TDA_TELEMETRY_FIELDS
        )
        for field in required_method_fields:
            if field not in metrics or metrics[field] is None:
                schema_errors.append(f"{path}: missing or null {method} telemetry metrics.{field}")
        bounded = ("accuracy", "macro_f1", "ece", "adaptation_rate", "update_rate", "prediction_change_rate")
        for field in bounded:
            if metrics.get(field) is None:
                continue
            value = finite_or_none(metrics.get(field))
            if value is None or not 0.0 <= value <= 1.0:
                range_errors.append(f"{path}: metrics.{field}={metrics.get(field)} outside [0, 1]")
        brier = finite_or_none(metrics.get("brier"))
        if brier is None or not 0.0 <= brier <= 2.0:
            range_errors.append(f"{path}: metrics.brier={metrics.get('brier')} outside [0, 2]")
        if int(metrics.get("samples", 0)) <= 0:
            range_errors.append(f"{path}: metrics.samples must be positive")
        for field in ("elapsed_seconds", "peak_gpu_memory_mb"):
            value = finite_or_none(metrics.get(field))
            if value is None or value < 0.0:
                range_errors.append(f"{path}: metrics.{field} must be finite and non-negative")
        for field in ("final_prototype_drift", "positive_cache_size", "negative_cache_size"):
            if metrics.get(field) is None:
                continue
            value = finite_or_none(metrics.get(field))
            if value is not None and value < 0.0:
                range_errors.append(f"{path}: metrics.{field}={value} is negative")
        for field in ACTION_TELEMETRY_FIELDS:
            if field not in metrics or metrics.get(field) is None:
                continue
            value = finite_or_none(metrics.get(field))
            if value is None:
                range_errors.append(f"{path}: metrics.{field}={metrics.get(field)} is invalid")
            elif field.endswith("_rate") and not 0.0 <= value <= 1.0:
                range_errors.append(f"{path}: metrics.{field}={value} outside [0, 1]")
            elif value < 0.0:
                range_errors.append(f"{path}: metrics.{field}={value} is negative")
        for field in ("ood_auroc", "ood_fpr95"):
            if field in record and record[field] is not None:
                value = finite_or_none(record[field])
                if value is None or not 0.0 <= value <= 1.0:
                    range_errors.append(f"{path}: {field}={record[field]} outside [0, 1]")
    add_check(checks, "receipt_schema", not schema_errors, "Required receipt fields are present", len(schema_errors))
    add_check(checks, "metric_ranges", not range_errors, "Numeric metrics are within their valid ranges", len(range_errors))
    errors.extend(schema_errors + range_errors)

    telemetry_errors: list[str] = []
    action_errors: list[str] = []
    for record in records:
        method = record.get("method")
        if method not in {"tda", "gated"}:
            continue
        metrics = record.get("metrics", {})
        required_fields = TDA_TELEMETRY_FIELDS if method == "tda" else GATED_ACTION_METRICS
        if any(field not in metrics or metrics[field] is None for field in required_fields):
            continue
        path = record.get("_path", "unknown")
        total = int(metrics["total_samples"])
        known = int(metrics["known_samples"])
        ood = int(metrics["ood_samples"])
        if known + ood != total:
            action_errors.append(f"{path}: known_samples + ood_samples != total_samples")
        if method == "gated":
            if int(metrics["accepted_known_count"]) + int(metrics["rejected_known_count"]) != known:
                action_errors.append(f"{path}: gated known action counts do not sum")
            if int(metrics["accepted_ood_count"]) + int(metrics["rejected_ood_count"]) != ood:
                action_errors.append(f"{path}: gated OOD action counts do not sum")
            if int(metrics["updated_known_count"]) > int(metrics["accepted_known_count"]):
                action_errors.append(f"{path}: gated known updates exceed accepted actions")
            if int(metrics["updated_ood_count"]) > int(metrics["accepted_ood_count"]):
                action_errors.append(f"{path}: gated OOD updates exceed accepted actions")
        else:
            for prefix in ("positive", "negative"):
                inserted = int(metrics[f"{prefix}_inserted_count"])
                inserted_known = int(metrics[f"{prefix}_inserted_known_count"])
                inserted_ood = int(metrics[f"{prefix}_inserted_ood_count"])
                if inserted_known + inserted_ood != inserted:
                    telemetry_errors.append(f"{path}: {prefix} insertion provenance does not sum")
                evicted = int(metrics[f"{prefix}_evicted_count"])
                evicted_known = int(metrics[f"{prefix}_evicted_known_count"])
                evicted_ood = int(metrics[f"{prefix}_evicted_ood_count"])
                if evicted_known + evicted_ood != evicted:
                    telemetry_errors.append(f"{path}: {prefix} eviction provenance does not sum")
                cache = float(metrics[f"{prefix}_cache_size"])
                cache_known = int(metrics[f"{prefix}_cache_known_size"])
                cache_ood = int(metrics[f"{prefix}_cache_ood_size"])
                cache_untracked = int(metrics[f"{prefix}_cache_untracked_size"])
                if cache_known + cache_ood + cache_untracked != int(cache):
                    telemetry_errors.append(f"{path}: {prefix} cache provenance does not sum")
    add_check(
        checks,
        "method_specific_ood_telemetry",
        not action_errors,
        "Gated and TDA receipts report internally consistent known/OOD action counts",
        len(action_errors),
    )
    errors.extend(action_errors)
    add_check(
        checks,
        "tda_known_ood_telemetry",
        not telemetry_errors,
        "TDA insertion, eviction, and final cache provenance counts are internally consistent",
        len(telemetry_errors),
    )
    errors.extend(telemetry_errors)

    summary = pd.read_csv(args.summary)
    summary_keyed = {
        (
            str(row.dataset),
            str(row.scenario),
            str(row.stream_order),
            int(row.seed),
            str(row.method),
        ): row
        for row in summary.itertuples(index=False)
    }
    parity_fields = [field for field in SUMMARY_COLUMNS if field in summary.columns]
    parity_fields.extend(field for field in ("known_count", "ood_count", "scenario_manifest_sha256") if field in summary.columns)
    omitted_summary_fields = [field for field in SUMMARY_COLUMNS if field not in summary.columns]
    summary_mismatches: list[str] = []
    for key, record in keyed.items():
        row = summary_keyed.get(key)
        if row is None:
            summary_mismatches.append(f"missing summary row for {key}")
            continue
        metrics = record.get("metrics", {})
        for field in parity_fields:
            receipt_value = (
                metrics.get(field)
                if field in METHOD_METRICS or field in ACTION_TELEMETRY_FIELDS
                else record.get(field)
            )
            summary_value = getattr(row, field, np.nan)
            if field.endswith("_sha256"):
                if str(receipt_value) != str(summary_value):
                    summary_mismatches.append(
                        f"{key} {field}: receipt={receipt_value!r} summary={summary_value!r}"
                    )
                continue
            receipt_number = finite_or_none(receipt_value)
            summary_number = finite_or_none(summary_value)
            if receipt_number is None and summary_number is None:
                continue
            if receipt_number is None or summary_number is None or not comparable_equal(receipt_number, summary_number):
                summary_mismatches.append(
                    f"{key} {field}: receipt={receipt_value!r} summary={summary_value!r}"
                )
    summary_complete = len(summary) == len(expected_keys) and not summary_mismatches
    add_check(
        checks,
        "summary_receipt_parity",
        summary_complete,
        f"summary rows={len(summary)}, receipt rows={len(keyed)}",
        len(summary_mismatches),
    )
    errors.extend(summary_mismatches)
    if omitted_summary_fields:
        findings.append(
            {
                "severity": "medium",
                "finding": f"The flat summary omits receipt fields {', '.join(omitted_summary_fields)}.",
                "impact": "Those fields remain available in per-method receipts but cannot be grouped from summary.csv.",
                "recommendation": "Include samples and prototype drift in the next summary schema so the audit and paper tables share one source.",
            }
        )

    pair_mismatches: list[str] = []
    grouped_pairs: dict[tuple[str, str, str, int], list[dict]] = defaultdict(list)
    for record in records:
        grouped_pairs[
            (str(record.get("dataset")), str(record.get("scenario")), str(record.get("stream_order")), int(record.get("seed")))
        ].append(record)
    for key, pair in grouped_pairs.items():
        if {record.get("method") for record in pair} != locked_methods:
            pair_mismatches.append(f"{key}: incomplete method pair")
            continue
        base_metrics = [record.get("base_known_metrics", {}) for record in pair]
        for field in ("accuracy", "macro_f1", "ece", "brier"):
            values = [metrics.get(field) for metrics in base_metrics]
            if len(values) == 2 and not comparable_equal(values[0], values[1]):
                pair_mismatches.append(f"{key} base_known_metrics.{field} differs between methods")
    add_check(
        checks,
        "paired_base_metrics",
        not pair_mismatches,
        "Base known-label metrics agree between TDA and gated receipts",
        len(pair_mismatches),
    )
    errors.extend(pair_mismatches)

    ood_mismatches: list[str] = []
    ood_groups: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for record in records:
        if str(record.get("scenario", "")).startswith("ood_"):
            ood_groups[(str(record["dataset"]), str(record["scenario"]), int(record["seed"]))].append(record)
    for key, group in ood_groups.items():
        for field in ("ood_auroc", "ood_fpr95"):
            values = [record.get(field) for record in group]
            finite_values = [value for value in values if value is not None]
            if finite_values and any(
                not comparable_equal(finite_values[0], value, tolerance=1e-6)
                for value in finite_values[1:]
            ):
                ood_mismatches.append(f"{key} {field} differs across methods or stream orders")
    add_check(
        checks,
        "shared_ood_metrics",
        not ood_mismatches,
        "Embedding OOD metrics are invariant across paired methods and orders",
        len(ood_mismatches),
    )
    errors.extend(ood_mismatches)

    identity_errors: list[str] = []
    for record in records:
        provenance = record.get("provenance", {})
        observations_file = provenance.get("observations_file")
        if not observations_file:
            continue
        receipt_dir = Path(record["_path"]).parent.resolve()
        path = (receipt_dir / str(observations_file)).resolve()
        if not path.is_relative_to(receipt_dir):
            identity_errors.append(f"{record['_path']}: observation sidecar escapes receipt directory")
            continue
        try:
            with np.load(path) as arrays:
                required = {"stream_indices", "stream_item_ids", "dataset_item_ids", "item_source", "ood_labels"}
                missing = required.difference(arrays.files)
                if missing:
                    identity_errors.append(f"{path}: missing {sorted(missing)}")
                    continue
                stream_ids = arrays["stream_item_ids"]
                if len(np.unique(stream_ids)) != len(stream_ids):
                    identity_errors.append(f"{path}: duplicate stream item IDs")
                if len(arrays["stream_indices"]) != len(stream_ids):
                    identity_errors.append(f"{path}: stream identity lengths differ")
                contract = record.get("stream_contract", {})
                if int(contract.get("stream_item_count", -1)) != len(stream_ids):
                    identity_errors.append(f"{path}: stream count does not match the contract")
                if contract.get("scenario_manifest_sha256") is None:
                    identity_errors.append(f"{path}: missing scenario manifest hash")
        except (OSError, ValueError) as error:
            identity_errors.append(f"{path}: {error}")
    add_check(
        checks,
        "stream_identity_provenance",
        not identity_errors,
        "Observation sidecars contain unique stream and dataset item identities",
        len(identity_errors),
    )
    errors.extend(identity_errors)

    risk_rows: list[dict[str, object]] = []
    for (dataset, scenario, order, method), group in summary.groupby(
        ["dataset", "scenario", "stream_order", "method"], sort=True
    ):
        row: dict[str, object] = {
            "dataset": dataset,
            "scenario": scenario,
            "stream_order": order,
            "method": method,
            "n_seeds": len(group),
        }
        for field in METHOD_METRICS:
            if field not in group.columns:
                continue
            values = pd.to_numeric(group[field], errors="coerce")
            if values.notna().any():
                row[f"mean_{field}"] = float(values.mean())
                row[f"max_{field}"] = float(values.max())
        risk_rows.append(row)
    risk_summary = pd.DataFrame(risk_rows)

    missing_tda_telemetry = [
        record.get("_path", "unknown")
        for record in records
        if record.get("method") == "tda"
        and any(field not in record.get("metrics", {}) for field in TDA_TELEMETRY_FIELDS)
    ]
    if missing_tda_telemetry:
        findings.append(
            {
                "severity": "high",
                "finding": "TDA receipts are missing the known/OOD cache telemetry fields.",
                "impact": "Those receipts cannot distinguish safe TDA behavior from cache updates caused by OOD items.",
                "recommendation": "Regenerate the stress matrix with the repaired TDA adapter before the held-out run.",
            }
        )
    missing_action_telemetry = [
        record.get("_path", "unknown")
        for record in records
        if any(
            field not in record.get("metrics", {})
            for field in (GATED_ACTION_METRICS if record.get("method") == "gated" else TDA_TELEMETRY_FIELDS)
        )
    ]
    if missing_action_telemetry:
        findings.append(
            {
                "severity": "medium",
                "finding": "Method-specific known/OOD action telemetry is incomplete.",
                "impact": "The receipts cannot separate OOD handling from shared detector quality metrics.",
                "recommendation": "Regenerate receipts with gated and TDA known/OOD action fields before held-out evaluation.",
            }
        )

    blocking_findings = [
        finding for finding in findings if finding["severity"] in {"critical", "high"}
    ]
    status = "pass" if not errors and not blocking_findings else "fail"
    report = {
        "status": status,
        "receipts_root": str(args.receipts_root),
        "summary": str(args.summary),
        "expected_receipts": len(expected_keys),
        "parsed_receipts": len(records),
        "unique_receipts": len(keyed),
        "summary_rows": len(summary),
        "checks": checks,
        "errors": errors,
        "findings": findings,
        "blocking_findings": len(blocking_findings),
        "risk_summary": risk_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    risk_summary.to_csv(args.output.with_name(args.output.stem + "_risk_summary.csv"), index=False)
    markdown = [
        "# Locked stress receipt audit",
        "",
        f"Status: **{status}**",
        "",
        f"Receipts parsed: {len(records)} of {len(expected_keys)} expected.",
        f"Summary rows: {len(summary)}.",
        "",
        "## Checks",
        "",
        "| Check | Status | Count | Detail |",
        "|---|---|---:|---|",
    ]
    markdown.extend(
        f"| {check['name']} | {check['status']} | {check['count']} | {check['detail']} |"
        for check in checks
    )
    markdown.extend(["", "## Findings", ""])
    markdown.extend(
        f"- **{finding['severity']}** {finding['finding']} {finding['impact']} Recommendation. {finding['recommendation']}"
        for finding in findings
    )
    args.output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "checks": checks, "finding_count": len(findings)}, indent=2))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
