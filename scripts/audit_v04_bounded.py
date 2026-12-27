"""Fail-closed audit for the bounded v0.4 development receipts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from rctta.protocol import load_manifest
from rctta.provenance import canonical_hash, file_sha256, git_revision, loaded_yaml
from rctta.v04_acceptance import PAIR_FIELDS, SUMMARY_FIELDS, assess_pairs
from rctta.v04_protocol import verify_v04_protocol_lock

if __package__:
    from .run_v04_bounded_matrix import _selection_indices, _selection_manifest
else:
    from run_v04_bounded_matrix import _selection_indices, _selection_manifest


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


def _verified_selections(directory, pools, seeds, cases, evaluation, errors):
    """Reconstruct each seed/source/level reservation once, independently of receipts."""
    counts = {item["dataset"]: item["source_count"] for item in pools["sources"]}
    selections = {}
    known = evaluation["target_limit"]
    for seed in seeds:
        for label, source in cases:
            if source is None:
                continue
            path = directory / "selection_manifests" / f"{source}__{label}__seed{seed}.json"
            try:
                if not path.resolve().is_relative_to(directory.resolve()):
                    raise ValueError("selection path escapes receipt directory")
                level = int(label.removeprefix("ood_")) / 100
                indices = _selection_indices(
                    counts[source], known, level, seed, evaluation["ood_limit"]
                )
                expected = _selection_manifest(
                    source_manifest=pools,
                    source_name=source,
                    known_count=known,
                    level=level,
                    seed=seed,
                    indices=indices,
                )
                if canonical_hash(load_manifest(path)) != canonical_hash(expected):
                    raise ValueError("selection does not match the locked source, seed and level")
                reference = {
                    "path": path.relative_to(directory).as_posix(),
                    "sha256": file_sha256(path),
                    "manifest_sha256": expected["manifest_sha256"],
                }
                selections[source, label, seed] = reference, {f"{source}:{i}" for i in indices}
            except (KeyError, OSError, TypeError, ValueError) as error:
                errors.append(f"{path}: {error}")
    if len(list((directory / "selection_manifests").glob("*.json"))) != len(selections):
        errors.append("unexpected development selection manifest set")
    return selections


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1].resolve()
    receipts_root = (
        args.receipts_root if args.receipts_root.is_absolute() else root / args.receipts_root
    )
    lock_path = (
        args.protocol_lock if args.protocol_lock.is_absolute() else root / args.protocol_lock
    )
    lock = loaded_yaml(lock_path)
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        verify_v04_protocol_lock(lock, root=root, lock_path=lock_path)
        _check(checks, "protocol_lock", True, "prepared v0.4 lock and all bound inputs verify")
    except (
        OSError,
        TypeError,
        ValueError,
        KeyError,
    ) as error:  # pragma: no cover - exercised by tamper checks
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

    # A pilot cannot declare its own coverage and pass as the locked matrix.
    evaluation = loaded_yaml(root / lock["provenance"]["config_path"])["evaluation"]
    split = load_manifest(root / lock["development"]["target_split_manifest"])
    known_count = evaluation["target_limit"]
    target_ids = {f"cifar100:{index}" for index in split["target_indices"][:known_count]}
    cases = [("clean", None)] + [
        (label, source)
        for source in lock["ood_sources"]
        for label in evaluation["contamination_levels"]
        if label != "clean"
    ]
    expected = [
        ("cifar100", scenario, label, source, order, seed, method)
        for seed in lock["seeds"]
        for order in lock["stream_orders"]
        for scenario in evaluation["scenarios"]
        for label, source in cases
        for method in ("frozen", "gated")
    ]
    summary, failures = assess_pairs(records, lock.get("acceptance", {}))
    schema = failures["receipt_schema"]
    provenance_errors = failures["receipt_provenance"] = []
    selection_errors = failures["ood_selection_manifests"] = []
    manifest_errors = failures["run_manifest"] = []
    pools = load_manifest(root / lock["development"]["ood_pool_manifests"][0])
    selections = _verified_selections(
        receipts_root, pools, lock["seeds"], cases, evaluation, selection_errors
    )
    expected_manifest = {
        "status": "generated",
        "evaluation_phase": "development",
        "protocol_lock_sha256": lock["provenance"]["lock_sha256"],
        "seeds": lock["seeds"],
        "orders": lock["stream_orders"],
        "scenarios": evaluation["scenarios"],
        "target_limit": known_count,
        "ood_limit": evaluation["ood_limit"],
        "ood_sources": lock["ood_sources"],
        "receipt_count": len(expected),
        "contamination_levels": evaluation["contamination_levels"],
        "split_manifest_sha256": split["manifest_sha256"],
    }
    for field, value in expected_manifest.items():
        if run_manifest.get(field) != value:
            manifest_errors.append(f"run manifest {field} differs from the locked matrix")
    revision = git_revision(root)
    by_key = {}
    for record in records:
        path = record.pop("_path")
        key = tuple(record.get(k) for k in (*PAIR_FIELDS, "method"))
        if not all(isinstance(part, (str, int, type(None))) for part in key):
            schema.append(f"{path}: invalid receipt identity")
            continue
        by_key[key] = record
        if (
            record.get("schema_version") != 1
            or record.get("evaluation_phase") != "development"
            or record.get("protocol_cycle") != "v0.4.0"
        ):
            schema.append(f"{path}: invalid schema, cycle or phase")
        if not isinstance(record.get("actions"), dict) or not isinstance(
            record.get("metrics"), dict
        ):
            schema.append(f"{path}: missing actions or metrics")
        elif any(
            isinstance(value, float) and not math.isfinite(value)
            for value in record["metrics"].values()
        ):
            schema.append(f"{path}: non-finite metrics")
        provenance = record.get("provenance")
        if (
            not isinstance(provenance, dict)
            or provenance.get("git_dirty") is not False
            or revision == "unavailable"
            or provenance.get("git_revision") != revision
            or any(
                provenance.get(k) != lock["provenance"][k]
                for k in (
                    "lock_sha256",
                    "config_path",
                    "config_sha256",
                    "config_file_sha256",
                    "code_sha256",
                    "split_manifests",
                    "artifacts",
                )
            )
        ):
            provenance_errors.append(f"{path}: dirty or mismatched revision, inputs or lock")
        source = record.get("ood_source")
        label = record.get("contamination")
        selection = record.get("selection_manifest")
        ood_ids = set()
        if (label, source) not in cases:
            selection_errors.append(f"{path}: invalid contamination and source")
            continue
        if source is None:
            if selection is not None:
                selection_errors.append(f"{path}: unexpected clean selection")
        else:
            verified = selections.get((source, label, record.get("seed")))
            if not verified or selection != verified[0]:
                selection_errors.append(f"{path}: wrong selection for source, seed and level")
                continue
            ood_ids = verified[1]
        ids = record.get("stream_item_ids")
        if (
            record.get("known_count") != known_count
            or record.get("ood_count") != len(ood_ids)
            or not isinstance(ids, list)
            or not all(isinstance(item, str) for item in ids)
            or len(ids) != known_count + len(ood_ids)
            or set(ids) != target_ids | ood_ids
        ):
            schema.append(f"{path}: incorrect stream item IDs or denominators")

    if len(records) != len(expected) or set(by_key) != set(expected):
        schema.append(
            f"expected exactly {len(expected)} unique locked receipts, got {len(records)}"
        )
    ordered = [by_key.get(key) for key in expected]
    digest = canonical_hash(ordered)
    if run_manifest.get("receipt_digest") != digest:
        manifest_errors.append("run manifest receipt digest mismatch")
    summary_errors = failures["summary_completeness"] = []
    try:
        stored = json.loads((receipts_root / "summary.json").read_text(encoding="utf-8"))
        if canonical_hash(stored) != digest:
            summary_errors.append("summary.json differs from ordered receipts")
        with (receipts_root / "summary.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(SUMMARY_FIELDS):
                summary_errors.append("summary header does not match the receipt schema")
            rows = list(reader)
        if len(rows) != len(expected):
            summary_errors.append("wrong number of summary rows")
        for index, (row, record) in enumerate(zip(rows, ordered), start=2):
            if record is None or not isinstance(record.get("metrics"), dict):
                summary_errors.append(f"summary line {index}: missing receipt or metrics")
                continue
            values = {k: record.get(k, record["metrics"].get(k, 0)) for k in SUMMARY_FIELDS}
            if row != {k: "" if v is None else str(v) for k, v in values.items()}:
                summary_errors.append(f"summary line {index}: values differ from receipt")
    except (OSError, csv.Error, ValueError) as error:
        summary_errors.append(str(error))
    for name, problems in failures.items():
        errors.extend(problems)
        _check(checks, name, not problems, f"{len(problems)} errors")
    passed = not errors and all(item["status"] == "PASS" for item in checks)
    audit = {
        "schema_version": 2,
        "status": "PASS" if passed else "FAIL",
        "receipts_root": str(receipts_root),
        "receipt_count": len(records),
        "expected_receipt_count": len(expected),
        "checks": checks,
        "errors": errors,
        "summary": summary,
    }
    output = args.output if args.output is not None else receipts_root / "receipt_policy_audit.json"
    output = output if output.is_absolute() else root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"status": audit["status"], "receipt_count": len(records), "errors": len(errors)},
            sort_keys=True,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
