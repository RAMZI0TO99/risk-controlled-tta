"""Fail-closed acceptance audit for a future held-out run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rctta.protocol import prediction_change_acceptance, verify_heldout_lock
from rctta.provenance import loaded_yaml, verify_lock_provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipts-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/heldout_evaluation_lock.yaml"))
    parser.add_argument("--parent-lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _finite(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _integer(value: object) -> int | None:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result


def _expected_keys(lock: dict) -> set[tuple[str, str, str, int, str]]:
    scenarios = set(lock["heldout"]["scenarios"])
    return {
        (str(dataset), str(scenario), str(order), int(seed), str(method))
        for dataset in lock["datasets"]
        for scenario in scenarios
        for order in lock["stream_orders"]
        for seed in lock["seeds"]
        for method in lock["methods"]
    }


def _key(record: dict) -> tuple[str, str, str, int, str]:
    return (
        str(record["dataset"]),
        str(record["scenario"]),
        str(record["stream_order"]),
        int(record["seed"]),
        str(record["method"]),
    )


def _accept_record(record: dict, rules: dict) -> tuple[bool, list[str]]:
    failures: list[str] = []
    required = (
        "evaluation_phase",
        "run_id",
        "manifest_sha256",
        "threshold_artifact_sha256",
        "known_samples",
        "ood_samples",
        "total_samples",
        "acceptance_checks",
        "base_known_metrics",
        "metrics",
        "provenance",
        "multiplicity",
    )
    failures.extend(field for field in required if field not in record)
    if record.get("evaluation_phase") != "held_out":
        failures.append("evaluation_phase is not held_out")
    if not isinstance(record.get("acceptance_checks"), dict):
        failures.append("acceptance_checks is missing or not a mapping")
    else:
        failures.extend(
            f"receipt acceptance check failed: {name}"
            for name, passed in record["acceptance_checks"].items()
            if passed is not True
        )
    known_samples = _integer(record.get("known_samples"))
    ood_samples = _integer(record.get("ood_samples"))
    total_samples = _integer(record.get("total_samples"))
    if known_samples is None or ood_samples is None or total_samples is None:
        failures.append("known/OOD denominators are not integers")
    elif known_samples + ood_samples != total_samples:
        failures.append("known/OOD denominators do not sum")
    metrics = record.get("metrics", {})
    baseline = record.get("base_known_metrics", {})
    if not isinstance(metrics, dict):
        failures.append("metrics is missing or not a mapping")
        metrics = {}
    if not isinstance(baseline, dict):
        failures.append("base_known_metrics is missing or not a mapping")
        baseline = {}
    prediction_check_name = (
        "prediction_change_or_safe_rejection"
        if rules.get("prediction_change_policy") == "change_or_safe_rejection"
        else "prediction_change_minimum"
    )
    acceptance_checks = record.get("acceptance_checks", {})
    if prediction_check_name not in acceptance_checks:
        failures.append(f"missing acceptance check: {prediction_check_name}")
    else:
        expected_prediction_check, _ = prediction_change_acceptance(metrics, rules)
        if acceptance_checks[prediction_check_name] is not expected_prediction_check:
            failures.append(f"acceptance check does not match telemetry: {prediction_check_name}")
    for metric, rule in rules["metrics"].items():
        candidate = _finite(metrics.get(metric))
        reference = _finite(baseline.get(metric))
        if candidate is None or reference is None:
            failures.append(f"missing baseline or candidate metric: {metric}")
            continue
        delta = candidate - reference
        margin = float(rule["margin"])
        if rule["direction"] == "maximize" and delta < -margin:
            failures.append(f"{metric} regression {delta:.6f} exceeds {-margin:.6f}")
        if rule["direction"] == "minimize" and delta > margin:
            failures.append(f"{metric} increase {delta:.6f} exceeds {margin:.6f}")
    updated_ood_count = _integer(metrics.get("updated_ood_count", 0))
    accepted_ood_count = _integer(metrics.get("accepted_ood_count", 0))
    positive_ood_cache = _integer(metrics.get("positive_cache_ood_size", 0))
    negative_ood_cache = _integer(metrics.get("negative_cache_ood_size", 0))
    if updated_ood_count is None or updated_ood_count > int(rules["max_ood_updates"]):
        failures.append("OOD updates exceed the held-out policy")
    if accepted_ood_count is None or accepted_ood_count > int(rules["max_ood_admissions"]):
        failures.append("OOD admissions exceed the held-out policy")
    if (
        positive_ood_cache is None
        or negative_ood_cache is None
        or positive_ood_cache + negative_ood_cache > int(rules["max_ood_cache_occupancy"])
    ):
        failures.append("OOD cache occupancy exceeds the held-out policy")
    drift = _finite(metrics.get("final_prototype_drift"))
    if drift is None or drift > float(rules["max_prototype_drift"]):
        failures.append("prototype drift exceeds the held-out policy")
    if record.get("target_labels_used_during_adaptation") is not False:
        failures.append("target labels were used during adaptation")
    if record.get("target_labels_used_during_calibration") is not False:
        failures.append("target labels were used during calibration")
    if record.get("ood_labels_used_during_calibration") is not False:
        failures.append("OOD labels were used during calibration")
    multiplicity = record.get("multiplicity", {})
    if multiplicity.get("method") != rules["multiplicity"]["method"]:
        failures.append("multiplicity method does not match the held-out lock")
    if "holm_adjusted_p_value" not in multiplicity:
        failures.append("Holm-adjusted p-value is missing")
    if _finite(multiplicity.get("holm_adjusted_p_value")) is None:
        failures.append("Holm-adjusted p-value is not finite")
    if record.get("manifest_sha256") != record.get("stream_contract", {}).get("scenario_manifest_sha256"):
        failures.append("receipt manifest hash does not match the stream contract")
    return not failures, failures


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    parent_path = args.parent_lock if args.parent_lock.is_absolute() else root / args.parent_lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock = loaded_yaml(lock_path)
    parent_lock = loaded_yaml(parent_path)
    verify_lock_provenance(parent_lock, root=root, config_path=config_path)
    verify_heldout_lock(lock, root=root, parent_lock=parent_lock, parent_lock_path=parent_path)
    receipts_root = args.receipts_root if args.receipts_root.is_absolute() else root / args.receipts_root
    receipt_paths = sorted(receipts_root.rglob("receipt.json"))
    records: list[dict] = []
    failures: list[str] = []
    for path in receipt_paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise TypeError("receipt root is not an object")
            record["_path"] = str(path)
            records.append(record)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            failures.append(f"{path}: {error}")
    expected = _expected_keys(lock)
    found: set[tuple[str, str, str, int, str]] = set()
    duplicate_keys: set[tuple[str, str, str, int, str]] = set()
    for record in records:
        try:
            key = _key(record)
        except (KeyError, TypeError, ValueError) as error:
            failures.append(f"{record.get('_path', 'unknown')}: invalid receipt identity {error}")
            continue
        if key in found:
            duplicate_keys.add(key)
        found.add(key)
    if not records:
        failures.append("no held-out receipts were found")
    if found != expected:
        failures.append(f"held-out receipt key set differs, expected {len(expected)}, found {len(found)}")
    if duplicate_keys:
        failures.append(f"duplicate held-out receipt keys: {sorted(duplicate_keys)}")
    run_ids = {str(record.get("run_id")) for record in records if record.get("run_id")}
    if len(run_ids) != 1:
        failures.append(f"expected one immutable held-out run_id, found {sorted(run_ids)}")
    for record in records:
        provenance = record.get("provenance", {})
        if not isinstance(provenance, dict):
            failures.append(f"{record.get('_path', 'unknown')}: missing provenance")
        else:
            if provenance.get("lock_sha256") != lock["provenance"]["lock_sha256"]:
                failures.append(f"{record.get('_path', 'unknown')}: held-out lock hash mismatch")
            threshold_artifact = record.get("threshold_artifact")
            threshold_hash = record.get("threshold_artifact_sha256")
            if not threshold_artifact or not threshold_hash:
                failures.append(f"{record.get('_path', 'unknown')}: missing threshold artifact provenance")
            else:
                threshold_path = root / str(threshold_artifact)
                try:
                    from rctta.provenance import file_sha256

                    if file_sha256(threshold_path) != threshold_hash:
                        failures.append(f"{record.get('_path', 'unknown')}: threshold artifact hash mismatch")
                except OSError as error:
                    failures.append(f"{threshold_path}: {error}")
        passed, reasons = _accept_record(record, lock["acceptance"])
        if not passed:
            try:
                identity = _key(record)
            except (KeyError, TypeError, ValueError):
                identity = record.get("_path", "unknown")
            failures.extend(f"{identity}: {reason}" for reason in reasons)
    report = {
        "status": "pass" if not failures else "fail",
        "receipts_root": str(receipts_root),
        "receipts": len(records),
        "expected_receipts": len(expected),
        "failures": failures,
        "lock_sha256": lock["provenance"]["lock_sha256"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(
        "# Held-out acceptance audit\n\n"
        f"Status: **{report['status']}**\n\n"
        f"Receipts: {len(records)} of {len(expected)} expected.\n\n"
        + "\n".join(f"- {failure}" for failure in failures)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
