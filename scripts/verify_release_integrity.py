"""Independent deep integrity auditor for locked v0.2.0 release evidence.

Verifies lock provenance and path containment, recomputes metrics and paired
hierarchical non-inferiority Holm p-values directly from observations.npz,
verifies all 45 unique OOD selection manifests (30 unique dev manifests across
120 dev OOD receipts and 15 unique held-out manifests across 30 held-out OOD
receipts), recomputes development OOD metrics from observations.npz, checks
summary JSON/CSV row parity against receipts, enforces H2/L7 telemetry
invariants across all 400 receipts, and optionally validates
configs/final_protocol_lock.yaml. Emits deterministic, host-path-free JSON and
Markdown reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from rctta.metrics import (
    classification_metrics,
    expected_calibration_error,
    multiclass_brier_score,
)
from rctta.protocol import (
    holm_adjust,
    load_manifest,
    prediction_change_acceptance,
    verify_heldout_lock,
    verify_ood_selection_manifest,
)
from rctta.provenance import (
    file_sha256,
    loaded_yaml,
    lock_sha256,
    verify_lock_provenance,
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
NONINFERIORITY_METRICS = ("accuracy", "ece", "brier")
NONINFERIORITY_RESAMPLES = 20000
NONINFERIORITY_WITHIN_RESAMPLES = 64
NONINFERIORITY_SEED = 20261219
EXPECTED_HELDOUT_ACCEPTANCE_KEYS = frozenset(
    {
        "accuracy_margin",
        "ece_margin",
        "brier_margin",
        "ood_updates_zero",
        "ood_admissions_zero",
        "ood_cache_zero",
        "prototype_drift_bound",
        "prediction_change_or_safe_rejection",
        "noninferiority_holm",
    }
)
SUMMARY_KEY_FIELDS = ("dataset", "scenario", "stream_order", "seed", "method")
OPTIONAL_SUMMARY_FIELDS = frozenset(
    {
        "ood_auroc",
        "ood_fpr95",
        "adaptation_rate",
        "update_rate",
        "final_prototype_drift",
        "prediction_change_rate",
        "positive_cache_size",
        "negative_cache_size",
        "total_samples",
        "known_samples",
        "ood_samples",
        "accepted_known_count",
        "accepted_ood_count",
        "updated_known_count",
        "updated_ood_count",
        "rejected_known_count",
        "rejected_ood_count",
        "known_adaptation_rate",
        "ood_adaptation_rate",
        "known_update_rate",
        "ood_update_rate",
        "known_prediction_change_rate",
        "ood_prediction_change_rate",
        "known_inference_adapted_count",
        "ood_inference_adapted_count",
        "rejected_shift_known_count",
        "rejected_shift_ood_count",
        "rejected_confidence_known_count",
        "rejected_confidence_ood_count",
        "rejected_agreement_known_count",
        "rejected_agreement_ood_count",
        "rejected_ood_known_count",
        "rejected_ood_ood_count",
        "ood_cache_occupancy",
        "positive_inserted_count",
        "positive_inserted_known_count",
        "positive_inserted_ood_count",
        "negative_inserted_count",
        "negative_inserted_known_count",
        "negative_inserted_ood_count",
        "positive_evicted_count",
        "positive_evicted_known_count",
        "positive_evicted_ood_count",
        "negative_evicted_count",
        "negative_evicted_known_count",
        "negative_evicted_ood_count",
        "positive_cache_known_size",
        "positive_cache_ood_size",
        "positive_cache_untracked_size",
        "negative_cache_known_size",
        "negative_cache_ood_size",
        "negative_cache_untracked_size",
        "prediction_change_rate_known",
        "prediction_change_rate_ood",
    }
)
HELDOUT_SUMMARY_FIELDS = frozenset(
    {
        "run_id",
        "dataset",
        "scenario",
        "stream_order",
        "seed",
        "method",
        "accuracy",
        "macro_f1",
        "ece",
        "brier",
        "samples",
        "known_count",
        "ood_count",
        "final_prototype_drift",
        "known_prediction_change_rate",
        "updated_ood_count",
        "accepted_ood_count",
        "ood_cache_occupancy",
        "holm_adjusted_p_value",
        "holm_reject_all",
        "scenario_manifest_sha256",
    }
)
DEV_SUMMARY_FIELDS = frozenset(
    {
        "run_id",
        "dataset",
        "scenario",
        "stream_order",
        "seed",
        "method",
        "accuracy",
        "macro_f1",
        "ece",
        "brier",
        "elapsed_seconds",
        "peak_gpu_memory_mb",
        "known_count",
        "ood_count",
        "scenario_manifest_sha256",
        "threshold_artifact_sha256",
        "samples",
    }
) | OPTIONAL_SUMMARY_FIELDS
_MISSING_SUMMARY_VALUE = object()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dev-root",
        type=Path,
        default=Path("results/stress_matrix/final_v0.2.0_scale4_dev"),
    )
    parser.add_argument(
        "--heldout-root",
        type=Path,
        default=Path("results/heldout_matrix/heldout_ae50615446d3"),
    )
    parser.add_argument("--dev-lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument(
        "--heldout-lock", type=Path, default=Path("configs/heldout_evaluation_lock.yaml")
    )
    parser.add_argument(
        "--final-lock", type=Path, default=Path("configs/final_protocol_lock.yaml")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--verify-final-lock", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve_output_paths(output: Path) -> tuple[Path, Path]:
    """Resolve JSON and Markdown output paths safely even when stems contain dots."""

    suffix = output.suffix.lower()
    if suffix == ".json":
        return output, output.with_suffix(".md")
    if suffix == ".md":
        return output.with_suffix(".json"), output
    return output.parent / (output.name + ".json"), output.parent / (output.name + ".md")


def _rel_posix(path: Path, root: Path) -> str:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return path.as_posix().replace("\\", "/")


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and bool(HEX64_RE.fullmatch(value))


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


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


def _receipt_summary_value(record: dict[str, Any], field: str) -> object:
    """Return the flat-summary value represented by a receipt field."""

    if field in record:
        return record[field]
    multiplicity = record.get("multiplicity")
    if isinstance(multiplicity, dict) and field in multiplicity:
        return multiplicity[field]
    metrics = record.get("metrics")
    if isinstance(metrics, dict) and field in metrics:
        return metrics[field]
    if isinstance(metrics, dict) and field == "known_count":
        return metrics.get("known_samples")
    if isinstance(metrics, dict) and field == "ood_count":
        return metrics.get("ood_samples")
    if field in OPTIONAL_SUMMARY_FIELDS:
        return None
    return _MISSING_SUMMARY_VALUE


def _summary_values_equal(left: object, right: object) -> bool:
    """Compare JSON/CSV values while treating null and NaN as equivalent."""

    if left is _MISSING_SUMMARY_VALUE or right is _MISSING_SUMMARY_VALUE:
        return False
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, str) or isinstance(right, str):
        return left is not None and right is not None and str(left) == str(right)
    if left is None or right is None:
        left_nan = isinstance(left, (float, np.floating)) and bool(np.isnan(left))
        right_nan = isinstance(right, (float, np.floating)) and bool(np.isnan(right))
        return (left is None and right is None) or (left is None and right_nan) or (
            right is None and left_nan
        )
    left_number = _finite(left)
    right_number = _finite(right)
    if left_number is None and right_number is None:
        try:
            return bool(left == right)
        except (TypeError, ValueError):
            return False
    if left_number is None or right_number is None:
        return False
    return bool(np.isclose(left_number, right_number, atol=1e-10, rtol=1e-10))


def _load_summary_rows(path: Path) -> list[dict[str, object]]:
    """Load a flat summary while preserving nulls from JSON and CSV."""

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
            raise TypeError("summary JSON must contain a list of objects")
        return [dict(row) for row in payload]
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        return [dict(row) for row in frame.to_dict(orient="records")]
    raise ValueError(f"unsupported summary format: {path.suffix}")


def _summary_receipt_parity(
    summary_path: Path,
    records: dict[tuple[str, str, str, int, str], dict[str, Any]],
    *,
    label: str,
    expected_fields: set[str] | None = None,
) -> list[str]:
    """Check every flat summary row against its receipt by identity."""

    failures: list[str] = []
    if not summary_path.is_file():
        return [f"{label}: missing {summary_path.name}"]
    try:
        rows = _load_summary_rows(summary_path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError, pd.errors.ParserError) as error:
        return [f"{label}: failed to read {summary_path.name}: {error}"]

    summary_by_key: dict[tuple[str, str, str, int, str], dict[str, object]] = {}
    inferred_fields: set[str] = set()
    for index, row in enumerate(rows):
        inferred_fields.update(row)
        if expected_fields is not None and set(row) != expected_fields:
            failures.append(
                f"{label}: row {index} fields differ from the locked summary schema"
            )
        try:
            key = tuple(
                str(row[field]) if field != "seed" else int(row[field])
                for field in SUMMARY_KEY_FIELDS
            )
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            failures.append(f"{label}: row {index} has invalid identity: {error}")
            continue
        if key in summary_by_key:
            failures.append(f"{label}: duplicate summary key {key}")
        summary_by_key[key] = row

    expected_keys = set(records)
    actual_keys = set(summary_by_key)
    for key in sorted(expected_keys - actual_keys):
        failures.append(f"{label}: missing summary row for {key}")
    for key in sorted(actual_keys - expected_keys):
        failures.append(f"{label}: unexpected summary row for {key}")
    if len(rows) != len(records):
        failures.append(f"{label}: rows={len(rows)} receipts={len(records)}")

    if expected_fields is None:
        expected_fields = inferred_fields

    for key in sorted(expected_keys & actual_keys):
        record = records[key]
        row = summary_by_key[key]
        for field in expected_fields:
            summary_value = row.get(field, _MISSING_SUMMARY_VALUE)
            receipt_value = _receipt_summary_value(record, field)
            if not _summary_values_equal(receipt_value, summary_value):
                if receipt_value is _MISSING_SUMMARY_VALUE:
                    detail = "receipt has no represented field"
                elif summary_value is _MISSING_SUMMARY_VALUE:
                    detail = "summary row is missing the field"
                else:
                    detail = f"receipt={receipt_value!r} summary={summary_value!r}"
                failures.append(
                    f"{label}: {key} {field}: {detail}"
                )
    return failures


def _recompute_ood_metrics(arrays: dict[str, np.ndarray]) -> tuple[float | None, float | None]:
    """Recompute AUROC and FPR95 using the locked stress-matrix convention."""

    try:
        scores = np.asarray(arrays["ood_scores"], dtype=np.float64)
        labels = np.asarray(arrays["ood_labels"], dtype=np.int8)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"missing or invalid OOD observation arrays: {error}") from error
    if scores.ndim != 1 or labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("ood_scores and ood_labels must be one-dimensional and equally sized")
    if len(np.unique(labels)) < 2:
        return None, None
    auroc = float(roc_auc_score(labels, scores))
    fpr, tpr, _ = roc_curve(labels, scores)
    at_95 = np.flatnonzero(tpr >= 0.95)
    fpr95 = float(fpr[at_95[0]]) if len(at_95) else 1.0
    return auroc, fpr95


def _metric_value(probabilities: np.ndarray, targets: np.ndarray, metric: str) -> float:
    if metric == "accuracy":
        return float(np.mean(probabilities.argmax(axis=1) == targets))
    if metric == "ece":
        return expected_calibration_error(probabilities, targets)
    if metric == "brier":
        return multiclass_brier_score(probabilities, targets)
    raise ValueError(f"Unknown metric: {metric}")


def _hierarchical_noninferiority_bootstrap(
    blocks: list[dict[str, np.ndarray]],
    metric: str,
    *,
    direction: str,
    margin: float,
    resamples: int,
    within_resamples: int,
    seed: int,
) -> tuple[float, float, float, float]:
    points: list[float] = []
    distributions: list[np.ndarray] = []
    for block_index, block in enumerate(blocks):
        targets = block["targets"]
        base_probs = block["base_probabilities"]
        gated_probs = block["gated_probabilities"]
        point = _metric_value(gated_probs, targets, metric) - _metric_value(
            base_probs, targets, metric
        )
        rng = np.random.default_rng(seed + block_index * 1009)
        draws = np.empty(within_resamples, dtype=np.float64)
        n_items = len(targets)
        for draw_index in range(within_resamples):
            sampled = rng.integers(0, n_items, size=n_items)
            draws[draw_index] = _metric_value(
                gated_probs[sampled], targets[sampled], metric
            ) - _metric_value(base_probs[sampled], targets[sampled], metric)
        points.append(point)
        distributions.append(draws)

    point_array = np.asarray(points, dtype=np.float64)
    distribution_array = np.asarray(distributions, dtype=np.float64)
    rng = np.random.default_rng(seed + 7919)
    block_indices = rng.integers(0, len(blocks), size=(resamples, len(blocks)))
    within_indices = rng.integers(0, within_resamples, size=(resamples, len(blocks)))
    bootstrap_means = distribution_array[block_indices, within_indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    if direction == "maximize":
        exceedances = int(np.sum(bootstrap_means <= -margin))
    elif direction == "minimize":
        exceedances = int(np.sum(bootstrap_means >= margin))
    else:
        raise ValueError(f"Unsupported metric direction: {direction}")
    p_raw = (exceedances + 1) / (resamples + 1)
    return float(point_array.mean()), float(lower), float(upper), float(p_raw)


def _check_contained_path(
    rel_value: object,
    *,
    base_dir: Path,
    label: str,
    failures: list[str],
) -> Path | None:
    if not isinstance(rel_value, str) or not rel_value.strip():
        failures.append(f"{label}: empty or non-string path")
        return None
    candidate = Path(rel_value)
    if candidate.is_absolute():
        failures.append(f"{label}: absolute path forbidden ({rel_value})")
        return None
    resolved = (base_dir / candidate).resolve()
    if not resolved.is_relative_to(base_dir.resolve()):
        failures.append(f"{label}: path escapes root ({rel_value})")
        return None
    return resolved


def verify_locks_and_containment(
    *,
    root: Path,
    dev_lock_path: Path,
    heldout_lock_path: Path,
    config_path: Path,
    final_lock_path: Path | None = None,
    verify_final_lock: bool = False,
) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    failures: list[str] = []
    dev_lock = loaded_yaml(dev_lock_path)
    heldout_lock = loaded_yaml(heldout_lock_path)
    try:
        verify_lock_provenance(dev_lock, root=root, config_path=config_path)
    except (OSError, TypeError, ValueError) as error:
        failures.append(f"dev_lock provenance failed: {error}")
    try:
        verify_heldout_lock(
            heldout_lock,
            root=root,
            parent_lock=dev_lock,
            parent_lock_path=dev_lock_path,
            config_path=config_path,
        )
    except (OSError, TypeError, ValueError) as error:
        failures.append(f"heldout_lock provenance failed: {error}")

    for lock_name, lock_obj in (("dev_lock", dev_lock), ("heldout_lock", heldout_lock)):
        prov = lock_obj.get("provenance", {})
        code_files = prov.get("code_files", [])
        if not isinstance(code_files, list) or not code_files:
            failures.append(f"{lock_name}: missing code_files")
        else:
            code_set = {str(item) for item in code_files}
            for required_mod in ("src/rctta/adaptation.py", "src/rctta/metrics.py"):
                if required_mod not in code_set:
                    failures.append(f"{lock_name}: missing {required_mod} in code_files")
            for rel in code_files:
                _check_contained_path(
                    rel, base_dir=root, label=f"{lock_name}.code_files", failures=failures
                )
        for mapping_key in ("split_manifests", "artifacts"):
            mapping = prov.get(mapping_key, {})
            if isinstance(mapping, dict):
                for rel in mapping:
                    _check_contained_path(
                        rel,
                        base_dir=root,
                        label=f"{lock_name}.{mapping_key}",
                        failures=failures,
                    )
        _check_contained_path(
            prov.get("config_path"),
            base_dir=root,
            label=f"{lock_name}.config_path",
            failures=failures,
        )
        if lock_name == "heldout_lock":
            _check_contained_path(
                prov.get("parent_lock_path"),
                base_dir=root,
                label="heldout_lock.parent_lock_path",
                failures=failures,
            )
            _check_contained_path(
                lock_obj.get("heldout", {}).get("source_split_manifest"),
                base_dir=root,
                label="heldout_lock.heldout.source_split_manifest",
                failures=failures,
            )

    if verify_final_lock:
        if final_lock_path is None or not final_lock_path.is_file():
            failures.append("final_protocol_lock: file missing")
        else:
            final_lock = loaded_yaml(final_lock_path)
            fprov = final_lock.get("provenance", {})
            if not isinstance(fprov, dict):
                failures.append("final_protocol_lock: missing provenance")
            else:
                if fprov.get("lock_sha256") != lock_sha256(final_lock):
                    failures.append("final_protocol_lock: canonical lock_sha256 mismatch")
                expected_map = {
                    "config_sha256": dev_lock["provenance"]["config_sha256"],
                    "code_sha256": dev_lock["provenance"]["code_sha256"],
                    "heldout_code_sha256": heldout_lock["provenance"]["code_sha256"],
                    "development_lock_sha256": dev_lock["provenance"]["lock_sha256"],
                    "heldout_lock_sha256": heldout_lock["provenance"]["lock_sha256"],
                }
                for key, expected_val in expected_map.items():
                    if fprov.get(key) != expected_val:
                        failures.append(f"final_protocol_lock: provenance.{key} mismatch")
            artifacts = final_lock.get("artifacts")
            if not isinstance(artifacts, list) or not artifacts:
                failures.append("final_protocol_lock: artifacts list missing or empty")
            else:
                for idx, entry in enumerate(artifacts):
                    if not isinstance(entry, dict):
                        failures.append(f"final_protocol_lock: artifacts[{idx}] is not a mapping")
                        continue
                    rel = entry.get("path")
                    expected_sha = entry.get("sha256")
                    resolved = _check_contained_path(
                        rel,
                        base_dir=root,
                        label=f"final_protocol_lock.artifacts[{idx}]",
                        failures=failures,
                    )
                    if not _is_hex64(expected_sha):
                        failures.append(
                            f"final_protocol_lock: artifacts[{idx}] invalid sha256"
                        )
                    elif resolved is not None:
                        if not resolved.is_file():
                            failures.append(f"final_protocol_lock: missing artifact {rel}")
                        elif file_sha256(resolved) != expected_sha:
                            failures.append(f"final_protocol_lock: sha256 mismatch for {rel}")

    return failures, dev_lock, heldout_lock


def _cifar10_test_labels_sha256(tar_path: Path) -> tuple[int, str]:
    with tarfile.open(tar_path, "r:gz") as archive:
        member = archive.extractfile("cifar-10-batches-py/test_batch")
        if member is None:
            raise FileNotFoundError("cifar-10-batches-py/test_batch missing from CIFAR-10 tar.gz")
        batch = pickle.load(member, encoding="bytes")
    labels = np.asarray(batch[b"labels"], dtype=np.int64)
    digest = hashlib.sha256(labels.tobytes()).hexdigest()
    return len(labels), digest


def _check_gated_observation_invariants(
    *,
    label: str,
    metrics: dict[str, Any],
    arrays: dict[str, np.ndarray],
    failures: list[str],
    check_base_probs: bool,
) -> None:
    ood_labels = arrays["ood_labels"]
    known_mask = ood_labels == 0
    ood_mask = ood_labels == 1
    adapt = arrays["action_adapt"].astype(bool)
    updated = arrays["action_updated"].astype(bool)
    changed = arrays["action_prediction_change"].astype(bool)
    inf_adapted = arrays["action_inference_adapted"].astype(bool)

    expected_counts = {
        "accepted_known_count": int((adapt & known_mask).sum()),
        "accepted_ood_count": int((adapt & ood_mask).sum()),
        "updated_known_count": int((updated & known_mask).sum()),
        "updated_ood_count": int((updated & ood_mask).sum()),
        "known_inference_adapted_count": int((inf_adapted & known_mask).sum()),
        "ood_inference_adapted_count": int((inf_adapted & ood_mask).sum()),
    }
    for field, expected_val in expected_counts.items():
        observed = _integer(metrics.get(field))
        if observed != expected_val:
            failures.append(f"{label}: metrics.{field}={observed} != observations ({expected_val})")
    if expected_counts["accepted_ood_count"] != 0:
        failures.append(f"{label}: non-zero OOD admissions ({expected_counts['accepted_ood_count']})")
    if expected_counts["updated_ood_count"] != 0:
        failures.append(f"{label}: non-zero OOD updates ({expected_counts['updated_ood_count']})")
    if _integer(metrics.get("ood_cache_occupancy")) != 0:
        failures.append(f"{label}: non-zero ood_cache_occupancy")

    known_change_rate = float(changed[known_mask].mean()) if known_mask.any() else 0.0
    ood_change_rate = float(changed[ood_mask].mean()) if ood_mask.any() else 0.0
    obs_known_rate = _finite(metrics.get("known_prediction_change_rate"))
    obs_ood_rate = _finite(metrics.get("ood_prediction_change_rate"))
    if obs_known_rate is None or not np.isclose(obs_known_rate, known_change_rate, atol=1e-12):
        failures.append(f"{label}: known_prediction_change_rate mismatch vs observations")
    if obs_ood_rate is None or not np.isclose(obs_ood_rate, ood_change_rate, atol=1e-12):
        failures.append(f"{label}: ood_prediction_change_rate mismatch vs observations")

    if bool(np.any((~inf_adapted) & changed)):
        failures.append(f"{label}: unemitted counterfactual prediction_change detected")

    update_positions = np.flatnonzero(updated)
    if len(update_positions) == 0:
        if bool(np.any(changed)):
            failures.append(f"{label}: non-zero action_prediction_change on zero-update stream")
        drift = _finite(metrics.get("final_prototype_drift"))
        if drift != 0.0:
            failures.append(f"{label}: zero-update final_prototype_drift={drift} != 0.0")
        if obs_known_rate != 0.0 or obs_ood_rate != 0.0:
            failures.append(f"{label}: zero-update prediction change rates != 0.0")
        if check_base_probs and not np.array_equal(
            arrays["known_probabilities"], arrays["base_known_probabilities"]
        ):
            failures.append(
                f"{label}: zero-update known_probabilities != base_known_probabilities"
            )
    else:
        first_update = int(update_positions[0])
        if bool(np.any(changed[: first_update + 1])):
            failures.append(
                f"{label}: pre-first-update action_prediction_change before index {first_update}"
            )

    if check_base_probs:
        emitted_changed_known = (
            arrays["known_probabilities"].argmax(axis=1)
            != arrays["base_known_probabilities"].argmax(axis=1)
        )
        if not np.array_equal(emitted_changed_known, changed[known_mask]):
            failures.append(
                f"{label}: argmax(known_probabilities)!=argmax(base_known_probabilities) disagrees with action_prediction_change"
            )


def audit_heldout_deep(
    *,
    root: Path,
    heldout_root: Path,
    heldout_lock: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    heldout_root_resolved = heldout_root.resolve()
    lock_prov = heldout_lock["provenance"]
    rules = heldout_lock["acceptance"]
    alpha = float(heldout_lock["multiplicity"]["alpha"])

    eurosat_split_path = root / "configs" / "splits" / "eurosat_split.json"
    heldout_split_path = root / "configs" / "splits" / "eurosat_heldout_split.json"
    eurosat_split = load_manifest(eurosat_split_path)
    heldout_split_file_sha = file_sha256(heldout_split_path)

    cifar_rel = "data/raw/cifar10/cifar-10-python.tar.gz"
    cifar_path = root / cifar_rel
    cifar_expected_sha = lock_prov["artifacts"].get(cifar_rel)
    cifar_labels_sha: str | None = None
    cifar_source_count = 10000
    if not cifar_path.is_file():
        failures.append(f"heldout: missing {cifar_rel}")
    elif file_sha256(cifar_path) != cifar_expected_sha:
        failures.append(f"heldout: {cifar_rel} SHA-256 mismatch vs lock")
    else:
        try:
            cifar_source_count, cifar_labels_sha = _cifar10_test_labels_sha256(cifar_path)
        except (OSError, KeyError, tarfile.TarError, pickle.UnpicklingError) as error:
            failures.append(f"heldout: failed reading CIFAR-10 test_batch labels: {error}")

    expected_keys = {
        (str(dataset), str(scenario), str(order), int(seed), str(method))
        for dataset in heldout_lock["datasets"]
        for scenario in heldout_lock["heldout"]["scenarios"]
        for order in heldout_lock["stream_orders"]
        for seed in heldout_lock["seeds"]
        for method in heldout_lock["methods"]
    }

    receipt_paths = sorted(heldout_root.rglob("receipt.json"))
    keyed_records: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    keyed_obs: dict[tuple[str, str, str, int, str], dict[str, np.ndarray]] = {}
    run_ids: set[str] = set()
    git_revisions: set[str] = set()
    threshold_cache: dict[Path, dict[str, Any]] = {}

    for path in receipt_paths:
        rel_label = _rel_posix(path, root)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise TypeError("receipt root is not a JSON object")
        except (OSError, json.JSONDecodeError, TypeError) as error:
            failures.append(f"{rel_label}: {error}")
            continue

        try:
            key = (
                str(record["dataset"]),
                str(record["scenario"]),
                str(record["stream_order"]),
                int(record["seed"]),
                str(record["method"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            failures.append(f"{rel_label}: invalid receipt identity: {error}")
            continue

        if key in keyed_records:
            failures.append(f"{rel_label}: duplicate held-out key {key}")
            continue
        keyed_records[key] = record

        run_id = record.get("run_id")
        if isinstance(run_id, str) and run_id.strip():
            run_ids.add(run_id.strip())
        else:
            failures.append(f"{rel_label}: missing run_id")

        prov = record.get("provenance")
        if not isinstance(prov, dict):
            failures.append(f"{rel_label}: missing provenance")
            continue
        for field in ("lock_sha256", "parent_lock_sha256", "config_sha256", "code_sha256"):
            if prov.get(field) != lock_prov.get(field):
                failures.append(f"{rel_label}: provenance.{field} mismatch")
        if prov.get("git_dirty") is not False:
            failures.append(f"{rel_label}: provenance.git_dirty must be False")
        if prov.get("config_path") != "configs/pilot.yaml":
            failures.append(f"{rel_label}: provenance.config_path != configs/pilot.yaml")
        rev = prov.get("git_revision")
        if isinstance(rev, str) and rev.strip() and rev.strip() != "unavailable":
            git_revisions.add(rev.strip())
        else:
            failures.append(f"{rel_label}: missing or unavailable git_revision")

        contract = record.get("stream_contract")
        manifest_sha = record.get("manifest_sha256")
        scenario_sha = record.get("scenario_manifest_sha256")
        if (
            not isinstance(manifest_sha, str)
            or not manifest_sha.strip()
            or not isinstance(contract, dict)
            or contract.get("scenario_manifest_sha256") != manifest_sha
            or scenario_sha != manifest_sha
        ):
            failures.append(
                f"{rel_label}: manifest_sha256 / stream_contract.scenario_manifest_sha256 mismatch or null"
            )

        checks = record.get("acceptance_checks")
        metrics = record.get("metrics")
        baseline = record.get("base_known_metrics")
        if not isinstance(checks, dict):
            failures.append(f"{rel_label}: acceptance_checks missing or not dict")
        else:
            if set(checks.keys()) != EXPECTED_HELDOUT_ACCEPTANCE_KEYS:
                failures.append(
                    f"{rel_label}: acceptance_checks key set mismatch: {sorted(checks.keys())}"
                )
            for check_name, passed in checks.items():
                if passed is not True:
                    failures.append(f"{rel_label}: acceptance_checks[{check_name}] is not True")
            if isinstance(metrics, dict):
                expected_pred_ok, _ = prediction_change_acceptance(metrics, rules)
                if checks.get("prediction_change_or_safe_rejection") is not expected_pred_ok:
                    failures.append(
                        f"{rel_label}: prediction_change_or_safe_rejection disagrees with telemetry"
                    )

        if not isinstance(metrics, dict) or not isinstance(baseline, dict):
            failures.append(f"{rel_label}: metrics or base_known_metrics missing")
            continue

        for field in (
            "updated_ood_count",
            "accepted_ood_count",
            "ood_cache_occupancy",
            "positive_cache_ood_size",
            "negative_cache_ood_size",
        ):
            val = _integer(metrics.get(field))
            if val is None or val != 0:
                failures.append(f"{rel_label}: metrics.{field} must be 0, got {metrics.get(field)!r}")

        src_cal = record.get("source_calibration")
        if not isinstance(src_cal, dict):
            failures.append(f"{rel_label}: missing source_calibration")
        else:
            if src_cal.get("manifest") != "configs/splits/eurosat_split.json":
                failures.append(f"{rel_label}: source_calibration.manifest mismatch")
            if src_cal.get("manifest_sha256") != eurosat_split["manifest_sha256"]:
                failures.append(f"{rel_label}: source_calibration.manifest_sha256 mismatch")
            if src_cal.get("heldout_target_manifest") != "configs/splits/eurosat_heldout_split.json":
                failures.append(f"{rel_label}: source_calibration.heldout_target_manifest mismatch")
            if src_cal.get("heldout_target_manifest_sha256") != heldout_split_file_sha:
                failures.append(
                    f"{rel_label}: source_calibration.heldout_target_manifest_sha256 mismatch"
                )
            if _integer(src_cal.get("item_count")) != len(eurosat_split["calibration_indices"]):
                failures.append(f"{rel_label}: source_calibration.item_count mismatch")
            if _integer(src_cal.get("target_overlap_count")) != 0:
                failures.append(f"{rel_label}: source_calibration.target_overlap_count != 0")
            if not _is_hex64(src_cal.get("features_sha256")):
                failures.append(f"{rel_label}: invalid source_calibration.features_sha256")
            if not _is_hex64(src_cal.get("pool_artifact_sha256")):
                failures.append(f"{rel_label}: invalid source_calibration.pool_artifact_sha256")

        thresh_rel = record.get("threshold_artifact")
        thresh_sha = record.get("threshold_artifact_sha256")
        thresh_path = _check_contained_path(
            thresh_rel, base_dir=root, label=f"{rel_label}.threshold_artifact", failures=failures
        )
        if thresh_path is not None:
            if not thresh_path.is_relative_to(heldout_root_resolved):
                failures.append(f"{rel_label}: threshold_artifact escapes heldout_root")
            elif not thresh_path.is_file() or file_sha256(thresh_path) != thresh_sha:
                failures.append(f"{rel_label}: threshold_artifact hash mismatch")
            else:
                if thresh_path not in threshold_cache:
                    threshold_cache[thresh_path] = json.loads(
                        thresh_path.read_text(encoding="utf-8")
                    )
                t_payload = threshold_cache[thresh_path]
                cal = record.get("calibration", {})
                for c_key in (
                    "shift_threshold",
                    "class_shift_thresholds",
                    "confidence_threshold",
                    "agreement_threshold",
                    "ood_threshold",
                ):
                    if t_payload.get(c_key) != cal.get(c_key):
                        failures.append(f"{rel_label}: threshold_artifact.{c_key} != calibration")
                if t_payload.get("source_calibration") != src_cal:
                    failures.append(
                        f"{rel_label}: threshold_artifact.source_calibration != receipt.source_calibration"
                    )

        obs_file = prov.get("observations_file")
        obs_sha = prov.get("observations_sha256")
        obs_path = _check_contained_path(
            obs_file,
            base_dir=path.parent,
            label=f"{rel_label}.observations_file",
            failures=failures,
        )
        if obs_path is None:
            continue
        if not obs_path.is_file() or file_sha256(obs_path) != obs_sha:
            failures.append(f"{rel_label}: observations_sha256 mismatch")
            continue

        with np.load(obs_path) as loaded:
            arrays = {name: np.asarray(loaded[name]).copy() for name in loaded.files}
        keyed_obs[key] = arrays

        known_samples = _integer(record.get("known_samples"))
        ood_samples = _integer(record.get("ood_samples"))
        total_samples = _integer(record.get("total_samples"))
        if (
            known_samples is None
            or ood_samples is None
            or total_samples is None
            or known_samples + ood_samples != total_samples
        ):
            failures.append(f"{rel_label}: invalid denominators")
            continue

        if not np.array_equal(
            arrays["ood_labels"].astype(np.int8),
            (arrays["item_source"] == 1).astype(np.int8),
        ):
            failures.append(f"{rel_label}: ood_labels != (item_source == 1)")

        recomputed_base = classification_metrics(
            arrays["base_known_probabilities"].astype(np.float64),
            arrays["known_targets"].astype(np.int64),
        )
        recomputed_gated = classification_metrics(
            arrays["known_probabilities"].astype(np.float64),
            arrays["known_targets"].astype(np.int64),
        )
        for m_name in ("accuracy", "macro_f1", "ece", "brier"):
            obs_b = _finite(baseline.get(m_name))
            obs_g = _finite(metrics.get(m_name))
            if obs_b is None or not np.isclose(obs_b, recomputed_base[m_name], atol=1e-6, rtol=0.0):
                failures.append(
                    f"{rel_label}: base_known_metrics.{m_name} disagrees with observations.npz"
                )
            if obs_g is None or not np.isclose(
                obs_g, recomputed_gated[m_name], atol=1e-6, rtol=0.0
            ):
                failures.append(f"{rel_label}: metrics.{m_name} disagrees with observations.npz")

        _check_gated_observation_invariants(
            label=rel_label,
            metrics=metrics,
            arrays=arrays,
            failures=failures,
            check_base_probs=True,
        )

        if str(record["scenario"]).startswith("ood_"):
            sel_rel = contract.get("ood_selection_manifest") if isinstance(contract, dict) else None
            sel_sha = (
                contract.get("ood_selection_manifest_sha256") if isinstance(contract, dict) else None
            )
            sel_path = _check_contained_path(
                sel_rel,
                base_dir=root,
                label=f"{rel_label}.ood_selection_manifest",
                failures=failures,
            )
            if sel_path is not None:
                if not sel_path.is_relative_to(heldout_root_resolved):
                    failures.append(f"{rel_label}: ood_selection_manifest escapes heldout_root")
                elif not sel_path.is_file() or file_sha256(sel_path) != sel_sha:
                    failures.append(f"{rel_label}: ood_selection_manifest file SHA-256 mismatch")
                elif cifar_labels_sha is not None:
                    try:
                        selected = verify_ood_selection_manifest(
                            sel_path,
                            target_dataset="eurosat",
                            source_dataset="cifar10",
                            source_count=cifar_source_count,
                            source_labels_sha256=cifar_labels_sha,
                            level=float(contract["ood_contamination_level"]),
                            known_count=known_samples,
                        )
                        obs_ood_ids = set(
                            arrays["dataset_item_ids"][arrays["item_source"] == 1].tolist()
                        )
                        if obs_ood_ids != set(selected.tolist()):
                            failures.append(
                                f"{rel_label}: observations OOD dataset_item_ids != selection manifest"
                            )
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        failures.append(f"{rel_label}: verify_ood_selection_manifest failed: {error}")

    if set(keyed_records.keys()) != expected_keys:
        failures.append(
            f"heldout: expected {len(expected_keys)} keys, found {len(keyed_records)}"
        )
    if len(run_ids) != 1:
        failures.append(f"heldout: expected 1 run_id, found {sorted(run_ids)}")
    if len(git_revisions) != 1:
        failures.append(f"heldout: expected 1 git_revision, found {sorted(git_revisions)}")

    # Independently recompute all 48 paired hierarchical non-inferiority intervals
    recomputed_intervals: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    families = sorted({(k[0], k[1], k[2]) for k in keyed_records})
    for family_index, (dataset, scenario, order) in enumerate(families):
        family_keys = sorted(
            (k for k in keyed_records if k[0] == dataset and k[1] == scenario and k[2] == order),
            key=lambda k: k[3],
        )
        if not all(k in keyed_obs for k in family_keys):
            failures.append(f"heldout family {dataset}:{scenario}:{order}: missing observations")
            continue
        blocks = [
            {
                "targets": keyed_obs[k]["known_targets"].astype(np.int64),
                "base_probabilities": keyed_obs[k]["base_known_probabilities"].astype(np.float64),
                "gated_probabilities": keyed_obs[k]["known_probabilities"].astype(np.float64),
            }
            for k in family_keys
        ]
        family_id = f"{dataset}:{scenario}:{order}"
        family_seed = NONINFERIORITY_SEED + family_index * 100003
        raw_p: dict[str, float] = {}
        stats: dict[str, tuple[float, float, float, float]] = {}
        for metric_index, m_name in enumerate(NONINFERIORITY_METRICS):
            rule = rules["metrics"][m_name]
            mean_d, lo, hi, p_val = _hierarchical_noninferiority_bootstrap(
                blocks,
                m_name,
                direction=str(rule["direction"]),
                margin=float(rule["margin"]),
                resamples=NONINFERIORITY_RESAMPLES,
                within_resamples=NONINFERIORITY_WITHIN_RESAMPLES,
                seed=family_seed + metric_index,
            )
            raw_p[m_name] = p_val
            stats[m_name] = (mean_d, lo, hi, p_val)

        adjusted, reject = holm_adjust(
            [raw_p[m] for m in NONINFERIORITY_METRICS], alpha=alpha
        )
        adj_map = {m: float(adjusted[i]) for i, m in enumerate(NONINFERIORITY_METRICS)}
        rej_map = {m: bool(reject[i]) for i, m in enumerate(NONINFERIORITY_METRICS)}
        expected_max_holm = float(np.max(adjusted))
        expected_reject_all = bool(np.all(reject))

        for m_name in NONINFERIORITY_METRICS:
            mean_d, lo, hi, p_val = stats[m_name]
            recomputed_intervals[(dataset, scenario, order, m_name)] = {
                "mean_difference": mean_d,
                "ci_lower": lo,
                "ci_upper": hi,
                "p_value": p_val,
                "holm_adjusted_p_value": adj_map[m_name],
                "holm_reject": rej_map[m_name],
            }

        first_mult: dict[str, Any] | None = None
        for k in family_keys:
            mult = keyed_records[k].get("multiplicity")
            if not isinstance(mult, dict):
                failures.append(f"heldout {k}: multiplicity missing")
                continue
            if first_mult is None:
                first_mult = mult
            elif mult != first_mult:
                failures.append(f"heldout {k}: multiplicity differs across seeds in {family_id}")

            if mult.get("method") != heldout_lock["multiplicity"]["method"]:
                failures.append(f"heldout {k}: multiplicity.method mismatch")
            if not np.isclose(_finite(mult.get("alpha")) or -1.0, alpha, atol=1e-12):
                failures.append(f"heldout {k}: multiplicity.alpha mismatch")
            if mult.get("test") != "paired_hierarchical_noninferiority_bootstrap":
                failures.append(f"heldout {k}: multiplicity.test mismatch")
            if _integer(mult.get("resamples")) != NONINFERIORITY_RESAMPLES:
                failures.append(f"heldout {k}: multiplicity.resamples != {NONINFERIORITY_RESAMPLES}")
            if _integer(mult.get("within_block_resamples")) != NONINFERIORITY_WITHIN_RESAMPLES:
                failures.append(
                    f"heldout {k}: multiplicity.within_block_resamples != {NONINFERIORITY_WITHIN_RESAMPLES}"
                )
            if _integer(mult.get("seed")) != NONINFERIORITY_SEED:
                failures.append(f"heldout {k}: multiplicity.seed != {NONINFERIORITY_SEED}")
            if mult.get("family_id") != family_id:
                failures.append(f"heldout {k}: multiplicity.family_id != {family_id}")

            obs_raw_map = mult.get("metric_p_values")
            obs_adj_map = mult.get("metric_holm_adjusted_p_values")
            if not isinstance(obs_raw_map, dict) or set(obs_raw_map.keys()) != set(
                NONINFERIORITY_METRICS
            ):
                failures.append(f"heldout {k}: metric_p_values key set != {NONINFERIORITY_METRICS}")
            else:
                for m_name in NONINFERIORITY_METRICS:
                    val = _finite(obs_raw_map.get(m_name))
                    if val is None or not np.isclose(val, raw_p[m_name], atol=1e-12, rtol=0.0):
                        failures.append(
                            f"heldout {k}: metric_p_values[{m_name}] disagrees with recomputed observations.npz"
                        )
            if not isinstance(obs_adj_map, dict) or set(obs_adj_map.keys()) != set(
                NONINFERIORITY_METRICS
            ):
                failures.append(
                    f"heldout {k}: metric_holm_adjusted_p_values key set != {NONINFERIORITY_METRICS}"
                )
            else:
                for m_name in NONINFERIORITY_METRICS:
                    val = _finite(obs_adj_map.get(m_name))
                    if val is None or not np.isclose(val, adj_map[m_name], atol=1e-12, rtol=0.0):
                        failures.append(
                            f"heldout {k}: metric_holm_adjusted_p_values[{m_name}] disagrees with recomputed"
                        )
            obs_max_p = _finite(mult.get("holm_adjusted_p_value"))
            if obs_max_p is None or not np.isclose(
                obs_max_p, expected_max_holm, atol=1e-12, rtol=0.0
            ):
                failures.append(f"heldout {k}: holm_adjusted_p_value disagrees with recomputed")
            if mult.get("holm_reject_all") is not expected_reject_all or not expected_reject_all:
                failures.append(f"heldout {k}: holm_reject_all failed")

    # Verify paired_intervals.json and paired_intervals.csv against recomputed values
    expected_interval_rows = (
        len(heldout_lock["datasets"])
        * len(heldout_lock["heldout"]["scenarios"])
        * len(heldout_lock["stream_orders"])
        * len(NONINFERIORITY_METRICS)
    )
    pi_json_path = heldout_root / "paired_intervals.json"
    pi_csv_path = heldout_root / "paired_intervals.csv"
    if not pi_json_path.is_file() or not pi_csv_path.is_file():
        failures.append("heldout: missing paired_intervals.json or paired_intervals.csv")
    else:
        pi_json = json.loads(pi_json_path.read_text(encoding="utf-8"))
        pi_csv = pd.read_csv(pi_csv_path)
        if len(pi_json) != expected_interval_rows or len(pi_csv) != expected_interval_rows:
            failures.append(
                f"heldout: expected {expected_interval_rows} paired_intervals rows, got json={len(pi_json)} csv={len(pi_csv)}"
            )
        else:
            json_by_key = {
                (str(row["dataset"]), str(row["scenario"]), str(row["stream_order"]), str(row["metric"])): row
                for row in pi_json
            }
            csv_by_key = {
                (str(row["dataset"]), str(row["scenario"]), str(row["stream_order"]), str(row["metric"])): row
                for row in pi_csv.to_dict(orient="records")
            }
            if set(json_by_key.keys()) != set(recomputed_intervals.keys()):
                failures.append("heldout: paired_intervals.json keys mismatch")
            if set(csv_by_key.keys()) != set(recomputed_intervals.keys()):
                failures.append("heldout: paired_intervals.csv keys mismatch")
            for ikey, expected_vals in recomputed_intervals.items():
                for source_label, table in (
                    ("paired_intervals.json", json_by_key),
                    ("paired_intervals.csv", csv_by_key),
                ):
                    row = table.get(ikey)
                    if row is None:
                        continue
                    for col in (
                        "mean_difference",
                        "ci_lower",
                        "ci_upper",
                        "p_value",
                        "holm_adjusted_p_value",
                    ):
                        val = _finite(row.get(col))
                        if val is None or not np.isclose(
                            val, expected_vals[col], atol=1e-12, rtol=0.0
                        ):
                            failures.append(
                                f"heldout {source_label} {ikey} {col}: {val} != {expected_vals[col]}"
                            )
                    if bool(row.get("holm_reject")) is not expected_vals["holm_reject"]:
                        failures.append(f"heldout {source_label} {ikey} holm_reject mismatch")

    for summary_name in ("summary.csv", "summary.json"):
        failures.extend(
            _summary_receipt_parity(
                heldout_root / summary_name,
                keyed_records,
                label=f"heldout {summary_name}",
                expected_fields=set(HELDOUT_SUMMARY_FIELDS),
            )
        )

    summary = {
        "receipts": len(keyed_records),
        "expected_receipts": len(expected_keys),
        "paired_intervals": len(recomputed_intervals),
        "summary_files": ["summary.csv", "summary.json"],
        "git_revisions": sorted(git_revisions),
        "run_ids": sorted(run_ids),
    }
    return failures, summary


def audit_dev_deep(
    *,
    root: Path,
    dev_root: Path,
    dev_lock: dict[str, Any],
    expected_git_revision: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    lock_prov = dev_lock["provenance"]
    eurosat_split = load_manifest(root / "configs" / "splits" / "eurosat_split.json")
    pet_split = load_manifest(root / "configs" / "splits" / "oxford_iiit_pet_split.json")

    expected_scenarios = {"clean"}
    expected_scenarios.update(
        f"{c}_s{dev_lock['stress_streams']['corruption_severity']}"
        for c in dev_lock["stress_streams"]["corruptions"]
    )
    expected_scenarios.update(
        f"ood_{int(lvl * 100):02d}"
        for lvl in dev_lock["stress_streams"]["ood_contamination_levels"]
    )
    expected_keys = {
        (str(d), str(s), str(o), int(seed), str(m))
        for d in dev_lock["datasets"]
        for s in expected_scenarios
        for o in dev_lock["stream_orders"]
        for seed in dev_lock["seeds"]
        for m in dev_lock["methods"]
    }

    receipt_paths = sorted(dev_root.rglob("receipt.json"))
    keyed_records: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    run_ids: set[str] = set()
    git_revisions: set[str] = set()
    clean_gated_count = 0
    ood_receipt_count = 0

    for path in receipt_paths:
        rel_label = _rel_posix(path, root)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise TypeError("receipt root is not a JSON object")
        except (OSError, json.JSONDecodeError, TypeError) as error:
            failures.append(f"{rel_label}: {error}")
            continue

        try:
            key = (
                str(record["dataset"]),
                str(record["scenario"]),
                str(record["stream_order"]),
                int(record["seed"]),
                str(record["method"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            failures.append(f"{rel_label}: invalid receipt identity: {error}")
            continue
        if key in keyed_records:
            failures.append(f"{rel_label}: duplicate dev key {key}")
            continue
        keyed_records[key] = record

        run_id = record.get("run_id")
        if isinstance(run_id, str) and run_id.strip():
            run_ids.add(run_id.strip())
        else:
            failures.append(f"{rel_label}: missing run_id")

        prov = record.get("provenance")
        if not isinstance(prov, dict):
            failures.append(f"{rel_label}: missing provenance")
            continue
        for field in ("lock_sha256", "config_sha256", "code_sha256"):
            if prov.get(field) != lock_prov.get(field):
                failures.append(f"{rel_label}: provenance.{field} mismatch")
        if prov.get("git_dirty") is not False:
            failures.append(f"{rel_label}: provenance.git_dirty must be False")
        if prov.get("config_path") != "configs/pilot.yaml":
            failures.append(f"{rel_label}: provenance.config_path != configs/pilot.yaml")
        rev = prov.get("git_revision")
        if isinstance(rev, str) and rev.strip() and rev.strip() != "unavailable":
            git_revisions.add(rev.strip())
        else:
            failures.append(f"{rel_label}: missing or unavailable git_revision")

        contract = record.get("stream_contract")
        manifest_sha = record.get("manifest_sha256")
        scenario_sha = record.get("scenario_manifest_sha256")
        if (
            not isinstance(manifest_sha, str)
            or not manifest_sha.strip()
            or not isinstance(contract, dict)
            or contract.get("scenario_manifest_sha256") != manifest_sha
            or scenario_sha != manifest_sha
        ):
            failures.append(
                f"{rel_label}: manifest_sha256 / stream_contract.scenario_manifest_sha256 mismatch or null"
            )

        src_cal = record.get("source_calibration")
        if not isinstance(src_cal, dict):
            failures.append(f"{rel_label}: missing source_calibration")
        else:
            cal_path = _check_contained_path(
                src_cal.get("manifest"),
                base_dir=root,
                label=f"{rel_label}.source_calibration.manifest",
                failures=failures,
            )
            if cal_path is not None and (
                not cal_path.is_file() or file_sha256(cal_path) != src_cal.get("manifest_sha256")
            ):
                failures.append(f"{rel_label}: source_calibration.manifest_sha256 mismatch")
            if _integer(src_cal.get("target_overlap_count")) != 0:
                failures.append(f"{rel_label}: source_calibration.target_overlap_count != 0")

        metrics = record.get("metrics")
        baseline = record.get("base_known_metrics")
        if not isinstance(metrics, dict) or not isinstance(baseline, dict):
            failures.append(f"{rel_label}: missing metrics or base_known_metrics")
            continue

        scenario = str(record["scenario"])
        dataset = str(record["dataset"])
        method = str(record["method"])
        selected_ood_indices: np.ndarray | None = None

        if scenario.startswith("ood_"):
            ood_receipt_count += 1
            for ood_field in ("ood_auroc", "ood_fpr95"):
                val = _finite(record.get(ood_field))
                if val is None or not (0.0 <= val <= 1.0):
                    failures.append(
                        f"{rel_label}: {ood_field} missing, non-finite, or outside [0, 1]"
                    )
            sel_rel = contract.get("ood_selection_manifest") if isinstance(contract, dict) else None
            sel_sha = (
                contract.get("ood_selection_manifest_sha256") if isinstance(contract, dict) else None
            )
            sel_path = _check_contained_path(
                sel_rel,
                base_dir=root,
                label=f"{rel_label}.ood_selection_manifest",
                failures=failures,
            )
            if sel_path is not None:
                if not sel_path.is_file() or file_sha256(sel_path) != sel_sha:
                    failures.append(f"{rel_label}: ood_selection_manifest file SHA-256 mismatch")
                else:
                    ood_source = "oxford_iiit_pet" if dataset == "eurosat" else "eurosat"
                    if ood_source == "oxford_iiit_pet":
                        src_count = int(pet_split["target_count"])
                        src_labels_sha = str(pet_split["target_labels_sha256"])
                    else:
                        src_count = int(eurosat_split["label_count"])
                        src_labels_sha = str(eurosat_split["labels_sha256"])
                    try:
                        selected_ood_indices = verify_ood_selection_manifest(
                            sel_path,
                            target_dataset=dataset,
                            source_dataset=ood_source,
                            source_count=src_count,
                            source_labels_sha256=src_labels_sha,
                            level=float(contract["ood_contamination_level"]),
                            known_count=int(record["known_count"]),
                        )
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        failures.append(f"{rel_label}: verify_ood_selection_manifest failed: {error}")

        if scenario == "clean" and method == "gated":
            clean_gated_count += 1
            for m_name, rule in dev_lock["acceptance"]["metrics"].items():
                cand = _finite(metrics.get(m_name))
                ref = _finite(baseline.get(m_name))
                if cand is None or ref is None:
                    failures.append(f"{rel_label}: non-finite clean {m_name} metric")
                    continue
                delta = cand - ref
                margin = float(rule["margin"])
                if not np.isfinite(delta):
                    failures.append(f"{rel_label}: non-finite clean {m_name} delta")
                elif rule["direction"] == "maximize" and delta < -margin:
                    failures.append(f"{rel_label}: clean {m_name} regression {delta:.6f}")
                elif rule["direction"] == "minimize" and delta > margin:
                    failures.append(f"{rel_label}: clean {m_name} increase {delta:.6f}")

        obs_file = prov.get("observations_file")
        obs_sha = prov.get("observations_sha256")
        obs_path = _check_contained_path(
            obs_file,
            base_dir=path.parent,
            label=f"{rel_label}.observations_file",
            failures=failures,
        )
        if obs_path is None:
            continue
        if not obs_path.is_file() or file_sha256(obs_path) != obs_sha:
            failures.append(f"{rel_label}: observations_sha256 mismatch")
            continue

        with np.load(obs_path) as loaded:
            arrays = {name: np.asarray(loaded[name]).copy() for name in loaded.files}

        if scenario.startswith("ood_"):
            try:
                recomputed_auroc, recomputed_fpr95 = _recompute_ood_metrics(arrays)
            except ValueError as error:
                failures.append(f"{rel_label}: {error}")
            else:
                for metric_name, expected_value in (
                    ("ood_auroc", recomputed_auroc),
                    ("ood_fpr95", recomputed_fpr95),
                ):
                    observed_value = _finite(record.get(metric_name))
                    if expected_value is None:
                        if observed_value is not None:
                            failures.append(
                                f"{rel_label}: {metric_name} should be null for a single-class OOD label set"
                            )
                    elif observed_value is None or not np.isclose(
                        observed_value, expected_value, atol=1e-12, rtol=0.0
                    ):
                        failures.append(
                            f"{rel_label}: {metric_name} disagrees with observations.npz"
                        )

        if "item_source" not in arrays or "ood_labels" not in arrays:
            failures.append(f"{rel_label}: observations.npz missing item_source or ood_labels")
        elif not np.array_equal(
            arrays["ood_labels"].astype(bool),
            arrays["item_source"] == 1,
        ):
            failures.append(f"{rel_label}: ood_labels != (item_source == 1)")

        if selected_ood_indices is not None:
            if "dataset_item_ids" not in arrays or "item_source" not in arrays:
                failures.append(
                    f"{rel_label}: observations.npz missing dataset_item_ids or item_source"
                )
            else:
                obs_ood_ids = set(
                    arrays["dataset_item_ids"][arrays["item_source"] == 1].astype(int).tolist()
                )
                if obs_ood_ids != set(selected_ood_indices.astype(int).tolist()):
                    failures.append(
                        f"{rel_label}: observations OOD dataset_item_ids != selection manifest"
                    )

        recomputed = classification_metrics(
            arrays["known_probabilities"].astype(np.float64),
            arrays["known_targets"].astype(np.int64),
        )
        for m_name in ("accuracy", "macro_f1", "ece", "brier"):
            obs_val = _finite(metrics.get(m_name))
            if obs_val is None or not np.isclose(
                obs_val, recomputed[m_name], atol=1e-6, rtol=0.0
            ):
                failures.append(f"{rel_label}: metrics.{m_name} disagrees with observations.npz")

        if method == "gated":
            _check_gated_observation_invariants(
                label=rel_label,
                metrics=metrics,
                arrays=arrays,
                failures=failures,
                check_base_probs=False,
            )

    if set(keyed_records.keys()) != expected_keys:
        failures.append(f"dev: expected {len(expected_keys)} keys, found {len(keyed_records)}")
    if clean_gated_count != 20:
        failures.append(f"dev: expected 20 clean gated receipts, found {clean_gated_count}")
    if ood_receipt_count != 120:
        failures.append(f"dev: expected 120 ood_* receipts, found {ood_receipt_count}")
    if len(run_ids) != 1:
        failures.append(f"dev: expected 1 run_id, found {sorted(run_ids)}")
    if len(git_revisions) != 1:
        failures.append(f"dev: expected 1 git_revision, found {sorted(git_revisions)}")
    elif expected_git_revision is not None and next(iter(git_revisions)) != expected_git_revision:
        failures.append(
            f"dev: git_revision {next(iter(git_revisions))} != heldout {expected_git_revision}"
        )

    # Dev paired_intervals.json & .csv parity and Holm recomputation
    pi_json_path = dev_root / "paired_intervals.json"
    pi_csv_path = dev_root / "paired_intervals.csv"
    if not pi_json_path.is_file() or not pi_csv_path.is_file():
        failures.append("dev: missing paired_intervals.json or paired_intervals.csv")
    else:
        pi_json = json.loads(pi_json_path.read_text(encoding="utf-8"))
        pi_csv = pd.read_csv(pi_csv_path)
        if len(pi_json) != 120 or len(pi_csv) != 120:
            failures.append(
                f"dev: expected 120 paired_intervals rows, got json={len(pi_json)} csv={len(pi_csv)}"
            )
        else:
            ci_cfg = dev_lock["confidence_intervals"]
            known_rows = [r for r in pi_json if r.get("comparison") == "tda_minus_gated"]
            ood_rows = [r for r in pi_json if r.get("comparison") == "shared_seed_mean"]
            if len(known_rows) != 96 or len(ood_rows) != 24:
                failures.append(
                    f"dev: expected 96 tda_minus_gated + 24 shared_seed_mean, got {len(known_rows)} + {len(ood_rows)}"
                )
            csv_by_key = {
                (
                    str(r["dataset"]),
                    str(r["scenario"]),
                    str(r["stream_order"]),
                    str(r["metric"]),
                    str(r["comparison"]),
                ): r
                for r in pi_csv.to_dict(orient="records")
            }
            for row in pi_json:
                rkey = (
                    str(row["dataset"]),
                    str(row["scenario"]),
                    str(row["stream_order"]),
                    str(row["metric"]),
                    str(row["comparison"]),
                )
                csv_row = csv_by_key.get(rkey)
                if csv_row is None:
                    failures.append(f"dev paired_intervals.csv missing {rkey}")
                    continue
                if row.get("bootstrap_method") != ci_cfg["method"]:
                    failures.append(f"dev paired_intervals {rkey}: bootstrap_method mismatch")
                if row.get("block_unit") != ci_cfg["block_unit"]:
                    failures.append(f"dev paired_intervals {rkey}: block_unit mismatch")
                if _integer(row.get("within_block_resamples")) != int(
                    ci_cfg["within_block_resamples"]
                ):
                    failures.append(f"dev paired_intervals {rkey}: within_block_resamples mismatch")
                for col in ("mean_difference", "ci_lower", "ci_upper"):
                    j_val = _finite(row.get(col))
                    c_val = _finite(csv_row.get(col))
                    if j_val is None or c_val is None or not np.isclose(
                        j_val, c_val, atol=1e-12, rtol=0.0
                    ):
                        failures.append(f"dev paired_intervals {rkey} {col}: json != csv")
                if row.get("comparison") == "tda_minus_gated":
                    if row.get("estimand") != ci_cfg["estimand"]:
                        failures.append(f"dev paired_intervals {rkey}: estimand mismatch")
                    if row.get("within_block_unit") != ci_cfg["within_block_unit"]:
                        failures.append(f"dev paired_intervals {rkey}: within_block_unit mismatch")
                    for p_col in ("p_value", "holm_adjusted_p_value"):
                        j_val = _finite(row.get(p_col))
                        c_val = _finite(csv_row.get(p_col))
                        if j_val is None or not (0.0 < j_val <= 1.0):
                            failures.append(
                                f"dev paired_intervals {rkey} {p_col}: invalid value {row.get(p_col)!r}"
                            )
                        elif c_val is None or not np.isclose(
                            j_val, c_val, atol=1e-12, rtol=0.0
                        ):
                            failures.append(f"dev paired_intervals {rkey} {p_col}: json != csv")

            alpha = float(dev_lock["multiplicity"]["alpha"])
            by_family: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
            for row in known_rows:
                by_family.setdefault(
                    (str(row["dataset"]), str(row["scenario"]), str(row["stream_order"])), []
                ).append(row)
            if len(by_family) != 32:
                failures.append(f"dev paired_intervals: expected 32 families, found {len(by_family)}")
            for fam, rows in sorted(by_family.items()):
                if len(rows) != 3:
                    failures.append(f"dev paired_intervals family {fam}: expected 3 metrics")
                    continue
                p_vals = [_finite(r.get("p_value")) for r in rows]
                if any(v is None or not (0.0 < v <= 1.0) for v in p_vals):
                    continue
                exp_adj, exp_rej = holm_adjust([float(v) for v in p_vals], alpha=alpha)
                for row, e_adj, e_rej in zip(rows, exp_adj, exp_rej, strict=True):
                    obs_adj = _finite(row.get("holm_adjusted_p_value"))
                    if obs_adj is None or not np.isclose(obs_adj, float(e_adj), atol=1e-12, rtol=0.0):
                        failures.append(
                            f"dev paired_intervals family {fam} {row['metric']}: holm_adjusted_p_value mismatch"
                        )
                    if bool(row.get("holm_reject")) is not bool(e_rej):
                        failures.append(
                            f"dev paired_intervals family {fam} {row['metric']}: holm_reject mismatch"
                        )

    # receipt_audit.json binding check
    audit_path = dev_root / "receipt_audit.json"
    if not audit_path.is_file():
        failures.append("dev: missing receipt_audit.json")
    else:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("status") != "pass":
            failures.append(f"dev receipt_audit.json: status={audit.get('status')!r} != 'pass'")
        if audit.get("findings") != []:
            failures.append(f"dev receipt_audit.json: non-empty findings ({len(audit.get('findings', []))})")
        if audit.get("blocking_findings") != 0:
            failures.append("dev receipt_audit.json: blocking_findings != 0")
        if audit.get("parsed_receipts") != 320:
            failures.append("dev receipt_audit.json: parsed_receipts != 320")
        expected_dev_rel = _rel_posix(dev_root, root)
        expected_sum_rel = _rel_posix(dev_root / "summary.csv", root)
        obs_rr = str(audit.get("receipts_root", "")).replace("\\", "/")
        obs_sum = str(audit.get("summary", "")).replace("\\", "/")
        if not (obs_rr == expected_dev_rel or obs_rr.endswith("/" + expected_dev_rel)):
            failures.append(f"dev receipt_audit.json: receipts_root not bound to {expected_dev_rel}")
        if not (obs_sum == expected_sum_rel or obs_sum.endswith("/" + expected_sum_rel)):
            failures.append(f"dev receipt_audit.json: summary not bound to {expected_sum_rel}")

    for summary_name in ("summary.csv", "summary.json"):
        failures.extend(
            _summary_receipt_parity(
                dev_root / summary_name,
                keyed_records,
                label=f"dev {summary_name}",
                expected_fields=set(DEV_SUMMARY_FIELDS),
            )
        )

    summary = {
        "receipts": len(keyed_records),
        "expected_receipts": len(expected_keys),
        "clean_gated_receipts": clean_gated_count,
        "ood_receipts": ood_receipt_count,
        "summary_files": ["summary.csv", "summary.json"],
        "git_revisions": sorted(git_revisions),
        "run_ids": sorted(run_ids),
    }
    return failures, summary


def verify_release(
    *,
    root: Path,
    dev_root: Path,
    heldout_root: Path,
    dev_lock_path: Path,
    heldout_lock_path: Path,
    config_path: Path,
    final_lock_path: Path | None = None,
    verify_final_lock: bool = False,
) -> dict[str, Any]:
    lock_failures, dev_lock, heldout_lock = verify_locks_and_containment(
        root=root,
        dev_lock_path=dev_lock_path,
        heldout_lock_path=heldout_lock_path,
        config_path=config_path,
        final_lock_path=final_lock_path,
        verify_final_lock=verify_final_lock,
    )
    ho_failures, ho_summary = audit_heldout_deep(
        root=root,
        heldout_root=heldout_root,
        heldout_lock=heldout_lock,
    )
    expected_rev = (
        ho_summary["git_revisions"][0] if len(ho_summary["git_revisions"]) == 1 else None
    )
    dev_failures, dev_summary = audit_dev_deep(
        root=root,
        dev_root=dev_root,
        dev_lock=dev_lock,
        expected_git_revision=expected_rev,
    )
    all_failures = [*lock_failures, *ho_failures, *dev_failures]
    status = "pass" if not all_failures else "fail"
    return {
        "schema_version": 1,
        "status": status,
        "verify_final_lock": bool(verify_final_lock),
        "dev_root": _rel_posix(dev_root, root),
        "heldout_root": _rel_posix(heldout_root, root),
        "dev_lock": _rel_posix(dev_lock_path, root),
        "heldout_lock": _rel_posix(heldout_lock_path, root),
        "final_lock": _rel_posix(final_lock_path, root) if final_lock_path is not None else None,
        "config": _rel_posix(config_path, root),
        "dev_lock_sha256": dev_lock["provenance"]["lock_sha256"],
        "heldout_lock_sha256": heldout_lock["provenance"]["lock_sha256"],
        "checks": {
            "locks_and_containment": {"status": "pass" if not lock_failures else "fail", "failures": len(lock_failures)},
            "heldout_deep_audit": {"status": "pass" if not ho_failures else "fail", "failures": len(ho_failures)},
            "dev_deep_audit": {"status": "pass" if not dev_failures else "fail", "failures": len(dev_failures)},
        },
        "heldout_summary": ho_summary,
        "dev_summary": dev_summary,
        "failure_count": len(all_failures),
        "failures": all_failures,
    }


def write_report(report: dict[str, Any], output: Path) -> tuple[Path, Path]:
    json_path, md_path = resolve_output_paths(output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_bytes = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    json_path.write_bytes(json_bytes)

    lines = [
        "# Deep Release Integrity Audit",
        "",
        f"Status: **{report['status']}**",
        "",
        f"- Development root: `{report['dev_root']}` ({report['dev_summary']['receipts']}/{report['dev_summary']['expected_receipts']} receipts)",
        f"- Held-out root: `{report['heldout_root']}` ({report['heldout_summary']['receipts']}/{report['heldout_summary']['expected_receipts']} receipts, {report['heldout_summary']['paired_intervals']} recomputed paired intervals)",
        f"- Development lock canonical SHA-256: `{report['dev_lock_sha256']}`",
        f"- Held-out lock canonical SHA-256: `{report['heldout_lock_sha256']}`",
        f"- Final protocol lock verified: `{report['verify_final_lock']}`",
        f"- Failure count: `{report['failure_count']}`",
        "",
        "## Sub-audits",
        "",
        "| Audit | Status | Failures |",
        "| --- | --- | ---: |",
    ]
    for name, info in report["checks"].items():
        lines.append(f"| {name} | {info['status']} | {info['failures']} |")
    if report["failures"]:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {item}" for item in report["failures"])
    md_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    md_path.write_bytes(md_bytes)
    return json_path, md_path


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1].resolve()
    dev_root = args.dev_root if args.dev_root.is_absolute() else root / args.dev_root
    heldout_root = (
        args.heldout_root if args.heldout_root.is_absolute() else root / args.heldout_root
    )
    dev_lock_path = args.dev_lock if args.dev_lock.is_absolute() else root / args.dev_lock
    heldout_lock_path = (
        args.heldout_lock if args.heldout_lock.is_absolute() else root / args.heldout_lock
    )
    final_lock_path = args.final_lock if args.final_lock.is_absolute() else root / args.final_lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    output = args.output if args.output.is_absolute() else root / args.output

    report = verify_release(
        root=root,
        dev_root=dev_root,
        heldout_root=heldout_root,
        dev_lock_path=dev_lock_path,
        heldout_lock_path=heldout_lock_path,
        config_path=config_path,
        final_lock_path=final_lock_path,
        verify_final_lock=bool(args.verify_final_lock),
    )
    write_report(report, output)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
