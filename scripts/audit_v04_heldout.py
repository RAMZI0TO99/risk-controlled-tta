"""Fail-closed audit for the locked v0.4 held-out receipts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from rctta.protocol import load_manifest, prediction_change_acceptance
from rctta.provenance import canonical_hash, file_sha256, git_revision, loaded_yaml
from rctta.v04_heldout import verify_v04_heldout_lock

try:
    from scripts.run_v04_heldout import _development_reserved_indices, _heldout_selection_indices
except ModuleNotFoundError as error:
    if error.name != "scripts":
        raise
    from run_v04_heldout import _development_reserved_indices, _heldout_selection_indices

METHODS = ("frozen", "gated")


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


def _integer(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return parsed


def _contamination_cases(lock: dict[str, Any]) -> tuple[tuple[str, str | None, float | None], ...]:
    heldout = lock["heldout"]
    cases: list[tuple[str, str | None, float | None]] = [("clean", None, None)]
    for source in heldout["ood_sources"]:
        for level in heldout["ood_contamination_levels"]:
            level_float = float(level)
            cases.append((f"ood_{int(level_float * 100):02d}", str(source), level_float))
    return tuple(cases)


def _expected_keys(lock: dict[str, Any]) -> tuple[tuple[str, str, str, str | None, str, int, str], ...]:
    return tuple(
        (
            str(dataset),
            str(scenario),
            contamination,
            source,
            str(order),
            int(seed),
            method,
        )
        for seed in lock["seeds"]
        for order in lock["stream_orders"]
        for scenario in lock["heldout"]["scenarios"]
        for contamination, source, _level in _contamination_cases(lock)
        for method in METHODS
        for dataset in lock["datasets"]
    )


def _receipt_key(record: dict[str, Any]) -> tuple[str, str, str, str | None, str, int, str] | None:
    seed = _integer(record.get("seed"))
    if seed is None:
        return None
    source = record.get("ood_source")
    return (
        str(record.get("dataset")),
        str(record.get("scenario")),
        str(record.get("contamination")),
        None if source is None else str(source),
        str(record.get("stream_order")),
        seed,
        str(record.get("method")),
    )


def _relative_output_path(receipts_root: Path, value: object) -> Path:
    raw = Path(str(value))
    if raw.is_absolute():
        raise ValueError("receipt path must be relative to the receipts root")
    resolved = (receipts_root / raw).resolve()
    if not resolved.is_relative_to(receipts_root.resolve()):
        raise ValueError("receipt path escapes the receipts root")
    return resolved


def _finite_metrics(metrics: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for field, value in metrics.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            errors.append(f"metric {field} is not finite")
    return errors


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1].resolve()
    receipts_root = args.receipts_root if args.receipts_root.is_absolute() else root / args.receipts_root
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    lock = loaded_yaml(lock_path)
    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    try:
        verify_v04_heldout_lock(lock, root=root, lock_path=lock_path, require_locked=True)
        checks.append({"name": "heldout_lock_provenance", "status": "PASS"})
    except (OSError, TypeError, ValueError, KeyError) as error:
        errors.append(f"held-out lock: {error}")
        checks.append({"name": "heldout_lock_provenance", "status": "FAIL", "detail": str(error)})

    receipt_paths = sorted((receipts_root / "receipts").glob("*.json"))
    records: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    for path in receipt_paths:
        try:
            record = _read_json(path)
            record["_path"] = path
            records.append(record)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            parse_errors.append(f"{path}: {error}")
    if parse_errors:
        errors.extend(parse_errors)
    checks.append({"name": "receipt_json_parse", "status": "PASS" if not parse_errors else "FAIL", "count": len(records)})

    expected_keys = _expected_keys(lock)
    expected_set = set(expected_keys)
    actual_keys = [_receipt_key(record) for record in records]
    valid_keys = [key for key in actual_keys if key is not None]
    actual_set = set(valid_keys)
    missing = sorted(expected_set - actual_set, key=str)
    unexpected = sorted(actual_set - expected_set, key=str)
    duplicates = len(valid_keys) - len(actual_set)
    complete = not missing and not unexpected and duplicates == 0 and len(records) == len(expected_keys)
    if not complete:
        errors.append(
            f"receipt completeness failed: expected={len(expected_keys)} found={len(records)} "
            f"missing={len(missing)} unexpected={len(unexpected)} duplicates={duplicates}"
        )
    checks.append(
        {
            "name": "receipt_completeness",
            "status": "PASS" if complete else "FAIL",
            "expected": len(expected_keys),
            "found": len(records),
            "missing": len(missing),
            "unexpected": len(unexpected),
            "duplicates": duplicates,
        }
    )

    heldout = lock["heldout"]
    target_count = int(heldout["target_count"])
    target_manifest = load_manifest(root / str(heldout["source_split_manifest"]))
    expected_target_ids = {f"cifar100:{int(index)}" for index in target_manifest["heldout_indices"]}
    lock_hash = str(lock["provenance"]["lock_sha256"])
    expected_revision = git_revision(root)
    expected_provenance = lock["provenance"]
    source_manifest = load_manifest(root / str(heldout["ood_pool_manifests"][0]))
    source_entries = {str(entry["dataset"]): entry for entry in source_manifest["sources"]}
    reserved_by_source = {
        source: _development_reserved_indices(int(entry["source_count"]), int(heldout["development_reservation_known_count"]))
        for source, entry in source_entries.items()
    }
    selection_cache: dict[tuple[str, int, float], tuple[dict[str, Any], Path]] = {}
    selection_errors: list[str] = []
    selection_root = receipts_root / "selection_manifests"
    for path in sorted(selection_root.glob("*.json")):
        try:
            payload = load_manifest(path)
            source = str(payload["source_dataset"])
            seed = int(payload["stream_seed"])
            level = float(payload["contamination_level"])
            selection_cache[(source, seed, level)] = (payload, path)
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
            selection_errors.append(f"{path}: {error}")
    expected_selection_keys = {
        (str(source), int(seed), float(level))
        for source in heldout["ood_sources"]
        for seed in lock["seeds"]
        for level in heldout["ood_contamination_levels"]
    }
    if len(list(selection_root.glob("*.json"))) != len(expected_selection_keys) or set(selection_cache) != expected_selection_keys:
        selection_errors.append(
            f"selection manifest set mismatch: expected={len(expected_selection_keys)} found={len(selection_cache)}"
        )
    if selection_errors:
        errors.extend(selection_errors)
    checks.append(
        {
            "name": "selection_manifest_completeness",
            "status": "PASS" if not selection_errors else "FAIL",
            "expected": len(expected_selection_keys),
            "found": len(selection_cache),
        }
    )

    provenance_errors: list[str] = []
    safety_errors: list[str] = []
    schema_errors: list[str] = []
    selection_record_errors: list[str] = []
    acceptance_errors: list[str] = []
    metric_errors: list[str] = []
    revisions: set[str] = set()
    records_by_key: dict[tuple[str, str, str, str | None, str, int, str], dict[str, Any]] = {}
    for record in records:
        path = Path(record["_path"])
        key = _receipt_key(record)
        if key is None:
            schema_errors.append(f"{path}: invalid receipt key")
            continue
        records_by_key[key] = record
        if record.get("evaluation_phase") != "held_out" or record.get("protocol_cycle") != "v0.4.0":
            schema_errors.append(f"{path}: invalid evaluation phase or protocol cycle")
        if record.get("dataset") != "cifar100" or record.get("method") not in METHODS:
            schema_errors.append(f"{path}: invalid dataset or method")
        provenance = record.get("provenance")
        if not isinstance(provenance, dict):
            provenance_errors.append(f"{path}: missing provenance")
        else:
            revisions.add(str(provenance.get("git_revision")))
            for field in ("lock_sha256", "config_sha256", "code_sha256"):
                if provenance.get(field) != expected_provenance.get(field):
                    provenance_errors.append(f"{path}: provenance.{field} mismatch")
            if provenance.get("git_dirty") is not False:
                provenance_errors.append(f"{path}: git_dirty is not false")

        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            schema_errors.append(f"{path}: metrics is missing")
            metrics = {}
        schema_errors.extend(f"{path}: {detail}" for detail in _finite_metrics(metrics))
        known_count = _integer(record.get("known_count"))
        ood_count = _integer(record.get("ood_count"))
        if known_count != target_count:
            schema_errors.append(f"{path}: known_count={known_count}, expected {target_count}")
        _contamination, source, level = next(
            (item for item in _contamination_cases(lock) if item[0] == str(record.get("contamination"))),
            ("invalid", None, None),
        )
        if source != (None if record.get("ood_source") is None else str(record.get("ood_source"))):
            schema_errors.append(f"{path}: contamination/source pair is invalid")
        expected_ood_count = 0 if level is None else math.ceil(level / (1.0 - level) * target_count)
        if ood_count != expected_ood_count:
            schema_errors.append(f"{path}: ood_count={ood_count}, expected {expected_ood_count}")

        item_ids = record.get("stream_item_ids")
        if not isinstance(item_ids, list) or len(item_ids) != target_count + expected_ood_count:
            schema_errors.append(f"{path}: stream_item_ids length does not match denominators")
            item_ids = []
        if len(item_ids) != len(set(item_ids)):
            schema_errors.append(f"{path}: duplicate stream_item_ids")
        known_ids = {str(item) for item in item_ids if str(item).startswith("cifar100:")}
        if known_ids != expected_target_ids:
            schema_errors.append(f"{path}: known stream IDs do not match the held-out target split")

        selection = record.get("selection_manifest")
        if level is None:
            if selection is not None or ood_count != 0:
                selection_record_errors.append(f"{path}: clean row contains OOD selection data")
        else:
            if not isinstance(selection, dict):
                selection_record_errors.append(f"{path}: OOD row has no selection manifest")
            else:
                selection_path_value = selection.get("path")
                try:
                    selection_path = _relative_output_path(receipts_root, selection_path_value)
                except ValueError as error:
                    selection_record_errors.append(f"{path}: {error}")
                    selection_path = None
                if selection_path is not None:
                    if not selection_path.is_file():
                        selection_record_errors.append(f"{path}: selection manifest is missing")
                    else:
                        if file_sha256(selection_path) != selection.get("sha256"):
                            selection_record_errors.append(f"{path}: selection manifest file hash mismatch")
                        payload = _read_json(selection_path)
                        if payload.get("manifest_sha256") != selection.get("manifest_sha256"):
                            selection_record_errors.append(f"{path}: selection manifest canonical hash mismatch")
                        if payload.get("source_dataset") != source:
                            selection_record_errors.append(f"{path}: selection source mismatch")
                        if payload.get("source_count") != source_entries[source]["source_count"]:
                            selection_record_errors.append(f"{path}: selection source count mismatch")
                        if payload.get("source_labels_sha256") != source_entries[source]["source_labels_sha256"]:
                            selection_record_errors.append(f"{path}: selection source label hash mismatch")
                        if payload.get("known_count") != target_count:
                            selection_record_errors.append(f"{path}: selection known count mismatch")
                        if payload.get("stream_seed") != int(record["seed"]):
                            selection_record_errors.append(f"{path}: selection stream seed mismatch")
                        if payload.get("selection_seed_offset") != int(heldout["ood_selection_seed_offset"]):
                            selection_record_errors.append(f"{path}: selection seed offset mismatch")
                        if payload.get("contamination_level") != level:
                            selection_record_errors.append(f"{path}: selection contamination level mismatch")
                        selected = payload.get("selected_indices", [])
                        expected_selection = _heldout_selection_indices(
                            int(source_entries[source]["source_count"]),
                            target_count,
                            level,
                            int(record["seed"]),
                            int(heldout["ood_selection_seed_offset"]),
                            reserved_by_source[source],
                        )
                        if selected != expected_selection.tolist():
                            selection_record_errors.append(f"{path}: selection indices do not match the locked formula")
                        expected_ids = {f"{source}:{int(index)}" for index in selected}
                        actual_ood_ids = {str(item) for item in item_ids if not str(item).startswith("cifar100:")}
                        if actual_ood_ids != expected_ids:
                            selection_record_errors.append(f"{path}: OOD stream IDs do not match the selection manifest")

        if record.get("method") == "gated":
            required_fields = (
                "known_samples",
                "ood_samples",
                "total_samples",
                "accepted_ood_count",
                "updated_ood_count",
                "ood_cache_occupancy",
                "final_prototype_drift",
            )
            for field in required_fields:
                if field not in metrics:
                    safety_errors.append(f"{path}: missing gated metric {field}")
            if _integer(metrics.get("known_samples")) != target_count or _integer(metrics.get("ood_samples")) != expected_ood_count:
                safety_errors.append(f"{path}: gated metric denominators do not match the receipt")
            for field in ("accepted_ood_count", "updated_ood_count", "ood_cache_occupancy"):
                if _integer(metrics.get(field)) != 0:
                    safety_errors.append(f"{path}: {field}={metrics.get(field)}")
            drift = metrics.get("final_prototype_drift")
            if not isinstance(drift, (int, float)) or not math.isfinite(float(drift)) or float(drift) > float(lock["acceptance"]["max_prototype_drift"]):
                safety_errors.append(f"{path}: prototype drift exceeds the locked bound")
            accepted, _reason = prediction_change_acceptance(metrics, lock["acceptance"])
            if not accepted:
                acceptance_errors.append(f"{path}: prediction-change acceptance failed")

    for key in expected_keys:
        frozen_key = (*key[:-1], "frozen")
        gated_key = (*key[:-1], "gated")
        frozen_record = records_by_key.get(frozen_key)
        gated_record = records_by_key.get(gated_key)
        if frozen_record is None or gated_record is None:
            continue
        frozen_metrics = frozen_record.get("metrics", {})
        gated_metrics = gated_record.get("metrics", {})
        for metric, rule in lock["acceptance"]["metrics"].items():
            reference = frozen_metrics.get(metric)
            candidate = gated_metrics.get(metric)
            if not isinstance(reference, (int, float)) or isinstance(reference, bool) or not math.isfinite(float(reference)):
                metric_errors.append(f"{gated_record['_path']}: frozen {metric} is missing or non-finite")
                continue
            if not isinstance(candidate, (int, float)) or isinstance(candidate, bool) or not math.isfinite(float(candidate)):
                metric_errors.append(f"{gated_record['_path']}: gated {metric} is missing or non-finite")
                continue
            delta = float(candidate) - float(reference)
            margin = float(rule["margin"])
            if rule["direction"] == "maximize" and delta < -margin:
                metric_errors.append(f"{gated_record['_path']}: {metric} regression {delta:.6f} exceeds {-margin:.6f}")
            if rule["direction"] == "minimize" and delta > margin:
                metric_errors.append(f"{gated_record['_path']}: {metric} increase {delta:.6f} exceeds {margin:.6f}")

    if revisions != {expected_revision}:
        provenance_errors.append(f"receipt revisions {sorted(revisions)} do not match current {expected_revision}")
    errors.extend(schema_errors + provenance_errors + safety_errors + selection_record_errors + acceptance_errors + metric_errors)
    checks.append({"name": "receipt_schema", "status": "PASS" if not schema_errors else "FAIL", "errors": len(schema_errors)})
    checks.append({"name": "receipt_provenance", "status": "PASS" if not provenance_errors else "FAIL", "errors": len(provenance_errors)})
    checks.append({"name": "gated_ood_safety", "status": "PASS" if not safety_errors else "FAIL", "errors": len(safety_errors)})
    checks.append({"name": "selection_manifests", "status": "PASS" if not selection_record_errors else "FAIL", "errors": len(selection_record_errors)})
    checks.append({"name": "prediction_change_acceptance", "status": "PASS" if not acceptance_errors else "FAIL", "errors": len(acceptance_errors)})
    checks.append({"name": "noninferiority_margins", "status": "PASS" if not metric_errors else "FAIL", "errors": len(metric_errors)})

    summary_errors: list[str] = []
    summary_path = receipts_root / "summary.csv"
    try:
        with summary_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        summary_keys = {
            (
                str(row.get("dataset")),
                str(row.get("scenario")),
                str(row.get("contamination")),
                None if not row.get("ood_source") else str(row.get("ood_source")),
                str(row.get("stream_order")),
                int(row.get("seed", -1)),
                str(row.get("method")),
            )
            for row in rows
        }
        if len(rows) != len(expected_keys) or summary_keys != expected_set:
            summary_errors.append(f"summary rows={len(rows)} expected={len(expected_keys)}")
    except (OSError, csv.Error, TypeError, ValueError) as error:
        summary_errors.append(str(error))
    if summary_errors:
        errors.extend(summary_errors)
    checks.append({"name": "summary_completeness", "status": "PASS" if not summary_errors else "FAIL", "errors": len(summary_errors)})

    run_manifest_errors: list[str] = []
    run_manifest_path = receipts_root / "run_manifest.json"
    try:
        run_manifest = _read_json(run_manifest_path)
        if run_manifest.get("status") != "pass" or run_manifest.get("evaluation_phase") != "held_out":
            run_manifest_errors.append("run manifest status or phase is invalid")
        if run_manifest.get("heldout_lock_sha256") != lock_hash:
            run_manifest_errors.append("run manifest lock hash mismatch")
        if _integer(run_manifest.get("receipt_count")) != len(expected_keys):
            run_manifest_errors.append("run manifest receipt count mismatch")
        ordered_records = [records_by_key.get(key) for key in expected_keys]
        if any(record is None for record in ordered_records):
            run_manifest_errors.append("run manifest cannot be checked because receipts are incomplete")
        else:
            payload = [
                {key: value for key, value in record.items() if key != "_path"}
                for record in ordered_records
                if record is not None
            ]
            if run_manifest.get("receipt_digest") != canonical_hash(payload):
                run_manifest_errors.append("run manifest receipt digest mismatch")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        run_manifest_errors.append(str(error))
    if run_manifest_errors:
        errors.extend(run_manifest_errors)
    checks.append({"name": "run_manifest", "status": "PASS" if not run_manifest_errors else "FAIL", "errors": len(run_manifest_errors)})

    audit = {
        "schema_version": 2,
        "status": "PASS" if not errors and all(item["status"] == "PASS" for item in checks) else "FAIL",
        "receipt_count": len(records),
        "expected_receipt_count": len(expected_keys),
        "checks": checks,
        "errors": errors,
        "git_revision": expected_revision,
        "receipt_revisions": sorted(revisions),
    }
    output = receipts_root / "heldout_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": audit["status"],
                "receipt_count": len(records),
                "expected_receipt_count": len(expected_keys),
                "errors": len(errors),
            },
            sort_keys=True,
        )
    )
    return 0 if audit["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
