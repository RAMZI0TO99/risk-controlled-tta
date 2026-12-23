"""Fail-closed acceptance audit for a held-out evaluation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rctta.protocol import (
    holm_adjust,
    load_manifest,
    prediction_change_acceptance,
    verify_heldout_lock,
)
from rctta.provenance import file_sha256, loaded_yaml, verify_lock_provenance

NONINFERIORITY_METRICS = ("accuracy", "ece", "brier")
REQUIRED_OBSERVATION_ARRAYS = (
    "stream_indices",
    "stream_item_ids",
    "dataset_item_ids",
    "item_source",
    "known_targets",
    "ood_labels",
    "ood_scores",
    "base_known_probabilities",
    "known_probabilities",
    "action_adapt",
    "action_updated",
    "action_prediction_change",
    "action_inference_adapted",
)
TOTAL_LENGTH_ARRAYS = (
    "stream_indices",
    "stream_item_ids",
    "dataset_item_ids",
    "item_source",
    "ood_labels",
    "ood_scores",
    "action_adapt",
    "action_updated",
    "action_prediction_change",
    "action_inference_adapted",
)
KNOWN_LENGTH_ARRAYS = (
    "known_targets",
    "base_known_probabilities",
    "known_probabilities",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipts-root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/heldout_evaluation_lock.yaml"))
    parser.add_argument("--parent-lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _integer(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float):
        if not np.isfinite(value) or not value.is_integer():
            return None
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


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
    elif known_samples < 0 or ood_samples < 0 or known_samples + ood_samples != total_samples:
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
    if not isinstance(acceptance_checks, dict):
        acceptance_checks = {}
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

    required_ood_fields = (
        "updated_ood_count",
        "accepted_ood_count",
        "ood_cache_occupancy",
        "positive_cache_ood_size",
        "negative_cache_ood_size",
    )
    ood_values: dict[str, int | None] = {}
    for field in required_ood_fields:
        if field not in metrics or metrics[field] is None:
            failures.append(f"missing required OOD telemetry field: {field}")
            ood_values[field] = None
        else:
            parsed = _integer(metrics[field])
            if parsed is None or parsed < 0:
                failures.append(f"invalid OOD telemetry field: {field}={metrics[field]!r}")
                ood_values[field] = None
            else:
                ood_values[field] = parsed

    if ood_values["updated_ood_count"] is not None and ood_values["updated_ood_count"] > int(
        rules["max_ood_updates"]
    ):
        failures.append("OOD updates exceed the held-out policy")
    if ood_values["accepted_ood_count"] is not None and ood_values["accepted_ood_count"] > int(
        rules["max_ood_admissions"]
    ):
        failures.append("OOD admissions exceed the held-out policy")
    max_ood_cache = int(rules["max_ood_cache_occupancy"])
    if ood_values["ood_cache_occupancy"] is not None and ood_values["ood_cache_occupancy"] > max_ood_cache:
        failures.append("OOD cache occupancy exceeds the held-out policy")
    if (
        ood_values["positive_cache_ood_size"] is not None
        and ood_values["negative_cache_ood_size"] is not None
        and ood_values["positive_cache_ood_size"] + ood_values["negative_cache_ood_size"] > max_ood_cache
    ):
        failures.append("positive+negative OOD cache occupancy exceeds the held-out policy")

    drift = _finite(metrics.get("final_prototype_drift"))
    if drift is None or drift < 0.0 or drift > float(rules["max_prototype_drift"]):
        failures.append("prototype drift exceeds the held-out policy")
    if record.get("target_labels_used_during_adaptation") is not False:
        failures.append("target labels were used during adaptation")
    if record.get("target_labels_used_during_calibration") is not False:
        failures.append("target labels were used during calibration")
    if record.get("ood_labels_used_during_calibration") is not False:
        failures.append("OOD labels were used during calibration")

    multiplicity = record.get("multiplicity")
    if not isinstance(multiplicity, dict):
        failures.append("multiplicity is missing or not a mapping")
    else:
        expected_method = rules["multiplicity"]["method"]
        expected_alpha = float(rules["multiplicity"]["alpha"])
        if multiplicity.get("method") != expected_method:
            failures.append("multiplicity method does not match the held-out lock")
        observed_alpha = _finite(multiplicity.get("alpha"))
        if observed_alpha is None or not np.isclose(observed_alpha, expected_alpha, atol=1e-12, rtol=0.0):
            failures.append("multiplicity alpha does not match the held-out lock")
        if multiplicity.get("test") != "paired_hierarchical_noninferiority_bootstrap":
            failures.append("multiplicity test must be paired_hierarchical_noninferiority_bootstrap")
        raw_map = multiplicity.get("metric_p_values")
        adj_map = multiplicity.get("metric_holm_adjusted_p_values")
        if not isinstance(raw_map, dict) or not isinstance(adj_map, dict):
            failures.append("multiplicity metric_p_values or metric_holm_adjusted_p_values missing")
        else:
            raw_list: list[float] = []
            adj_list: list[float] = []
            p_valid = True
            for metric_name in NONINFERIORITY_METRICS:
                raw_val = _finite(raw_map.get(metric_name))
                adj_val = _finite(adj_map.get(metric_name))
                if raw_val is None or not (0.0 < raw_val <= 1.0):
                    failures.append(f"invalid raw non-inferiority p-value for {metric_name}")
                    p_valid = False
                if adj_val is None or not (0.0 < adj_val <= 1.0):
                    failures.append(f"invalid Holm-adjusted p-value for {metric_name}")
                    p_valid = False
                if raw_val is not None and adj_val is not None:
                    raw_list.append(raw_val)
                    adj_list.append(adj_val)
            if p_valid and len(raw_list) == len(NONINFERIORITY_METRICS):
                expected_adj, expected_reject = holm_adjust(raw_list, alpha=expected_alpha)
                if not np.allclose(adj_list, expected_adj, atol=1e-12, rtol=1e-12):
                    failures.append("metric_holm_adjusted_p_values do not match holm_adjust(metric_p_values)")
                holm_p = _finite(multiplicity.get("holm_adjusted_p_value"))
                expected_max_p = float(np.max(expected_adj))
                if holm_p is None or not (0.0 < holm_p <= 1.0):
                    failures.append("Holm-adjusted p-value is missing or outside (0, 1]")
                elif not np.isclose(holm_p, expected_max_p, atol=1e-12, rtol=1e-12):
                    failures.append("holm_adjusted_p_value does not equal max(metric_holm_adjusted_p_values)")
                elif holm_p > expected_alpha:
                    failures.append(f"holm_adjusted_p_value {holm_p:.6f} exceeds alpha {expected_alpha:.6f}")
                if multiplicity.get("holm_reject_all") is not True or not bool(np.all(expected_reject)):
                    failures.append("non-inferiority Holm family rejection failed")
        if acceptance_checks.get("noninferiority_holm") is not True:
            failures.append("missing or failed acceptance check: noninferiority_holm")

    if record.get("manifest_sha256") != record.get("stream_contract", {}).get("scenario_manifest_sha256"):
        failures.append("receipt manifest hash does not match the stream contract")
    return not failures, failures


def _validate_receipt_provenance_and_artifacts(
    record: dict,
    *,
    root: Path,
    receipts_root: Path,
    lock: dict,
) -> tuple[list[str], str | None]:
    failures: list[str] = []
    receipt_path = Path(record.get("_path", "unknown"))
    receipt_dir = receipt_path.parent.resolve()
    receipts_root_resolved = receipts_root.resolve()
    lock_prov = lock["provenance"]
    provenance = record.get("provenance")
    revision: str | None = None

    if not isinstance(provenance, dict):
        failures.append(f"{receipt_path}: missing provenance")
        return failures, None

    for field in ("lock_sha256", "parent_lock_sha256", "config_sha256", "code_sha256"):
        if provenance.get(field) != lock_prov.get(field):
            failures.append(f"{receipt_path}: provenance.{field} mismatch")
    if provenance.get("git_dirty") is not False:
        failures.append(f"{receipt_path}: provenance.git_dirty must be False")
    raw_revision = provenance.get("git_revision")
    if isinstance(raw_revision, str) and raw_revision.strip() and raw_revision.strip() != "unavailable":
        revision = raw_revision.strip()
    else:
        failures.append(f"{receipt_path}: missing or unavailable git_revision")

    source_calibration = record.get("source_calibration")
    if (
        not isinstance(source_calibration, dict)
        or _integer(source_calibration.get("target_overlap_count")) != 0
        or not isinstance(source_calibration.get("features_sha256"), str)
        or not source_calibration.get("features_sha256")
        or not isinstance(source_calibration.get("feature_shape"), list)
        or len(source_calibration["feature_shape"]) != 2
        or any(_integer(dim) is None or int(dim) <= 0 for dim in source_calibration["feature_shape"])
    ):
        failures.append(f"{receipt_path}: missing or invalid disjoint source_calibration provenance")

    threshold_artifact = record.get("threshold_artifact")
    threshold_hash = record.get("threshold_artifact_sha256")
    if not threshold_artifact or not threshold_hash:
        failures.append(f"{receipt_path}: missing threshold artifact provenance")
    else:
        threshold_path = (root / str(threshold_artifact)).resolve()
        if not threshold_path.is_relative_to(receipts_root_resolved):
            failures.append(f"{receipt_path}: threshold artifact escapes receipts_root")
        else:
            try:
                if file_sha256(threshold_path) != threshold_hash:
                    failures.append(f"{receipt_path}: threshold artifact hash mismatch")
            except OSError as error:
                failures.append(f"{threshold_path}: {error}")

    if str(record.get("scenario", "")).startswith("ood_"):
        contract = record.get("stream_contract", {})
        selection_manifest = contract.get("ood_selection_manifest") if isinstance(contract, dict) else None
        selection_hash = (
            contract.get("ood_selection_manifest_sha256") if isinstance(contract, dict) else None
        )
        if not selection_manifest or not selection_hash:
            failures.append(f"{receipt_path}: missing OOD selection manifest provenance")
        else:
            selection_path = (root / str(selection_manifest)).resolve()
            if not selection_path.is_relative_to(receipts_root_resolved):
                failures.append(f"{receipt_path}: OOD selection manifest escapes receipts_root")
            else:
                try:
                    if file_sha256(selection_path) != selection_hash:
                        failures.append(f"{receipt_path}: OOD selection manifest hash mismatch")
                    load_manifest(selection_path)
                except (OSError, ValueError, json.JSONDecodeError) as error:
                    failures.append(f"{selection_path}: {error}")

    observations_file = provenance.get("observations_file")
    observations_hash = provenance.get("observations_sha256")
    if not observations_file or not observations_hash:
        failures.append(f"{receipt_path}: missing observation sidecar provenance")
    else:
        observations_path = (receipt_dir / str(observations_file)).resolve()
        if not observations_path.is_relative_to(receipt_dir):
            failures.append(f"{receipt_path}: observation sidecar escapes receipt directory")
        else:
            try:
                if file_sha256(observations_path) != observations_hash:
                    failures.append(f"{receipt_path}: observations_sha256 mismatch")
                else:
                    known_samples = _integer(record.get("known_samples"))
                    ood_samples = _integer(record.get("ood_samples"))
                    total_samples = _integer(record.get("total_samples"))
                    with np.load(observations_path) as arrays:
                        missing_arrays = set(REQUIRED_OBSERVATION_ARRAYS).difference(arrays.files)
                        if missing_arrays:
                            failures.append(
                                f"{receipt_path}: observations.npz missing arrays {sorted(missing_arrays)}"
                            )
                        elif (
                            known_samples is not None
                            and ood_samples is not None
                            and total_samples is not None
                        ):
                            for name in TOTAL_LENGTH_ARRAYS:
                                if len(arrays[name]) != total_samples:
                                    failures.append(
                                        f"{receipt_path}: observations[{name}] length != total_samples"
                                    )
                            for name in KNOWN_LENGTH_ARRAYS:
                                if len(arrays[name]) != known_samples:
                                    failures.append(
                                        f"{receipt_path}: observations[{name}] length != known_samples"
                                    )
                            if len(np.unique(arrays["stream_item_ids"])) != total_samples:
                                failures.append(f"{receipt_path}: duplicate stream_item_ids")
                            ood_labels = arrays["ood_labels"]
                            if int((ood_labels == 1).sum()) != ood_samples or int(
                                (ood_labels == 0).sum()
                            ) != known_samples:
                                failures.append(f"{receipt_path}: ood_labels counts do not match denominators")
                            unemitted_change = (~arrays["action_inference_adapted"].astype(bool)) & arrays[
                                "action_prediction_change"
                            ].astype(bool)
                            if bool(np.any(unemitted_change)):
                                failures.append(
                                    f"{receipt_path}: unemitted counterfactual prediction_change detected"
                                )
            except (OSError, ValueError) as error:
                failures.append(f"{observations_path}: {error}")

    return failures, revision


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    parent_path = args.parent_lock if args.parent_lock.is_absolute() else root / args.parent_lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock = loaded_yaml(lock_path)
    parent_lock = loaded_yaml(parent_path)
    verify_lock_provenance(parent_lock, root=root, config_path=config_path)
    verify_heldout_lock(
        lock,
        root=root,
        parent_lock=parent_lock,
        parent_lock_path=parent_path,
        config_path=config_path,
    )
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

    receipt_revisions: set[str] = set()
    for record in records:
        prov_failures, revision = _validate_receipt_provenance_and_artifacts(
            record,
            root=root,
            receipts_root=receipts_root,
            lock=lock,
        )
        failures.extend(prov_failures)
        if revision is not None:
            receipt_revisions.add(revision)
        passed, reasons = _accept_record(record, lock["acceptance"])
        if not passed:
            try:
                identity = _key(record)
            except (KeyError, TypeError, ValueError):
                identity = record.get("_path", "unknown")
            failures.extend(f"{identity}: {reason}" for reason in reasons)
    if records and len(receipt_revisions) != 1:
        failures.append(
            f"expected one consistent git_revision across receipts, found {sorted(receipt_revisions)}"
        )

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
