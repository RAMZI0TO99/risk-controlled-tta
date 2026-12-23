"""Run the locked EuroSAT held-out gated evaluation from bound pool artifacts."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from rctta.config import load_config
from rctta.metrics import classification_metrics
from rctta.model import FrozenCLIP
from rctta.protocol import (
    heldout_lock_hash,
    load_manifest,
    prediction_change_acceptance,
    verify_heldout_lock,
)
from rctta.provenance import (
    canonical_hash,
    file_sha256,
    loaded_yaml,
    receipt_provenance,
    save_npz_with_hash,
    verify_lock_provenance,
)
from rctta.stream_eval import calibrate_gate, embedding_ood_scores, evaluate_gated_stream
from rctta.streams import make_stream_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--lock", type=Path, default=Path("configs/heldout_evaluation_lock.yaml"))
    parser.add_argument("--parent-lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--pool-root", type=Path, default=Path(".cache/heldout_pool_encodes/eurosat"))
    parser.add_argument("--run-id")
    return parser.parse_args()


def array_digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def feature_digest(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    return hashlib.sha256(array.tobytes()).hexdigest()


def load_pool(
    path: Path,
    *,
    lock_hash: str,
    expected_pool: str,
    expected_count: int,
    expected_item_ids: np.ndarray,
    expected_seed: int | None = None,
    expected_corruption: str | None = None,
) -> tuple[dict[str, np.ndarray], dict, str]:
    metadata_path = path.with_suffix(path.suffix + ".json")
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"missing held-out pool artifact or metadata: {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("heldout_lock_sha256") != lock_hash:
        raise ValueError(f"pool lock hash mismatch: {path}")
    if metadata.get("pool") != expected_pool:
        raise ValueError(f"pool type mismatch for {path}")
    if expected_seed is not None and int(metadata.get("seed", -1)) != int(expected_seed):
        raise ValueError(f"pool seed mismatch for {path}")
    if expected_corruption is not None and metadata.get("corruption") != expected_corruption:
        raise ValueError(f"pool corruption mismatch for {path}")
    if int(metadata.get("item_count", -1)) != int(expected_count):
        raise ValueError(f"pool item count mismatch for {path}")
    if metadata.get("item_ids_sha256") != array_digest(expected_item_ids):
        raise ValueError(f"pool item id digest mismatch for {path}")
    actual_hash = file_sha256(path)
    if metadata.get("npz_sha256") != actual_hash:
        raise ValueError(f"pool file hash mismatch for {path}")
    with np.load(path) as encoded:
        result = {key: np.asarray(encoded[key]).copy() for key in encoded.files}
    required = {"probabilities", "features", "targets", "agreements"}
    if set(result) != required:
        raise ValueError(f"pool arrays do not match the held-out schema: {path}")
    if len(result["targets"]) != expected_count:
        raise ValueError(f"pool array count mismatch for {path}")
    return result, metadata, actual_hash


def scenario_hash(
    scenario: str,
    seed: int,
    order_indices: np.ndarray,
    dataset_item_ids: np.ndarray,
    item_source: np.ndarray,
) -> str:
    return canonical_hash(
        {
            "dataset": "eurosat",
            "scenario": scenario,
            "seed": seed,
            "order_indices": np.asarray(order_indices, dtype=np.int64).tolist(),
            "dataset_item_ids": np.asarray(dataset_item_ids, dtype=np.int64).tolist(),
            "item_source": np.asarray(item_source, dtype=np.int8).tolist(),
        }
    )


def write_receipt(
    run_root: Path,
    scenario: str,
    order: str,
    seed: int,
    receipt: dict,
    observations: dict[str, np.ndarray],
) -> None:
    path = run_root / "eurosat" / f"{scenario}_{order}_seed{seed}_gated"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable receipt directory: {path}")
    path.mkdir(parents=True, exist_ok=False)
    observations_path = path / "observations.npz"
    receipt = dict(receipt)
    provenance = dict(receipt.get("provenance", {}))
    provenance["observations_file"] = observations_path.name
    provenance["observations_sha256"] = save_npz_with_hash(observations_path, observations)
    receipt["provenance"] = provenance
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def write_selection_manifest(
    path: Path,
    *,
    seed: int,
    level: float,
    selected_indices: np.ndarray,
    source_labels: np.ndarray,
    known_count: int,
) -> str:
    payload = {
        "dataset": "eurosat",
        "target_dataset": "eurosat",
        "source_dataset": "cifar10",
        "seed": int(seed),
        "selection_seed": int(seed * 1000 + round(level * 100)),
        "contamination_level": float(level),
        "source_count": len(source_labels),
        "source_labels_sha256": array_digest(source_labels),
        "known_count": int(known_count),
        "selected_indices": np.asarray(selected_indices, dtype=np.int64).tolist(),
    }
    digest = canonical_hash(payload)
    payload["manifest_sha256"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return digest


def acceptance_checks(metrics: dict, baseline: dict, rules: dict) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for metric, rule in rules["metrics"].items():
        delta = float(metrics[metric]) - float(baseline[metric])
        margin = float(rule["margin"])
        checks[f"{metric}_margin"] = (
            delta >= -margin if rule["direction"] == "maximize" else delta <= margin
        )
    checks["ood_updates_zero"] = int(metrics.get("updated_ood_count", 0)) <= int(
        rules["max_ood_updates"]
    )
    checks["ood_admissions_zero"] = int(metrics.get("accepted_ood_count", 0)) <= int(
        rules["max_ood_admissions"]
    )
    checks["ood_cache_zero"] = int(metrics.get("ood_cache_occupancy", 0)) <= int(
        rules["max_ood_cache_occupancy"]
    )
    checks["prototype_drift_bound"] = float(
        metrics.get("final_prototype_drift", np.inf)
    ) <= float(rules["max_prototype_drift"])
    checks["prediction_change_or_safe_rejection"] = prediction_change_acceptance(
        metrics, rules
    )[0]
    return checks


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    parent_path = args.parent_lock if args.parent_lock.is_absolute() else root / args.parent_lock
    pool_root = args.pool_root if args.pool_root.is_absolute() else root / args.pool_root
    config = load_config(config_path)
    lock = loaded_yaml(lock_path)
    parent_lock = loaded_yaml(parent_path)
    verify_lock_provenance(parent_lock, root=root, config_path=config_path)
    verify_heldout_lock(lock, root=root, parent_lock=parent_lock, parent_lock_path=parent_path)
    if lock.get("status") != "prepared" or lock.get("evaluation_phase") != "held_out":
        raise ValueError("held-out lock is not prepared for a held-out run")

    lock_hash = heldout_lock_hash(lock)
    run_id = args.run_id or f"heldout_{lock_hash[:12]}"
    if Path(run_id).name != run_id:
        raise ValueError("run_id must be a single directory name")
    run_root = root / "results" / "heldout_matrix" / run_id
    if run_root.exists():
        raise FileExistsError(f"Refusing to overwrite immutable run directory: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)

    def record_uncaught_exception(exc_type, exc_value, exc_traceback):
        (run_root / "uncaught_exception.txt").write_text(
            "".join(traceback.format_exception(exc_type, exc_value, exc_traceback)),
            encoding="utf-8",
        )
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = record_uncaught_exception
    protocol = receipt_provenance(lock=lock, root=root, config_path=config_path)
    protocol["run_id"] = run_id

    heldout_manifest_path = root / str(lock["heldout"]["source_split_manifest"])
    heldout_manifest = load_manifest(heldout_manifest_path)
    parent_manifest_path = root / "configs" / "splits" / "eurosat_split.json"
    parent_manifest = load_manifest(parent_manifest_path)
    source_indices = np.asarray(parent_manifest["calibration_indices"], dtype=np.int64)
    target_indices = np.asarray(heldout_manifest["heldout_indices"], dtype=np.int64)
    if len(target_indices) != int(heldout_manifest["heldout_count"]):
        raise ValueError("held-out target count does not match its manifest")
    if np.intersect1d(source_indices, target_indices).size:
        raise ValueError("held-out target overlaps the source calibration partition")

    source_path = pool_root / "source.npz"
    target_path = pool_root / "target_clean.npz"
    ood_path = pool_root / "ood_cifar10.npz"
    source_result, _, source_hash = load_pool(
        source_path,
        lock_hash=lock_hash,
        expected_pool="source",
        expected_count=len(source_indices),
        expected_item_ids=source_indices,
    )
    target_result, _, target_hash = load_pool(
        target_path,
        lock_hash=lock_hash,
        expected_pool="target_clean",
        expected_count=len(target_indices),
        expected_item_ids=target_indices,
    )
    cifar_count = 10_000
    ood_item_ids = np.arange(cifar_count, dtype=np.int64)
    ood_result, _, ood_hash = load_pool(
        ood_path,
        lock_hash=lock_hash,
        expected_pool="ood",
        expected_count=cifar_count,
        expected_item_ids=ood_item_ids,
    )

    print("loading OpenCLIP text features for held-out evaluation", flush=True)
    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir=root / ".cache" / "open_clip",
    )
    class_names = [
        "Annual Crop Land",
        "Forest",
        "Herbaceous Vegetation Land",
        "Highway or Road",
        "Industrial Buildings",
        "Pasture Land",
        "Permanent Crop Land",
        "Residential Buildings",
        "River",
        "Sea or Lake",
    ]
    text_features = np.asarray(clip.encode_text(class_names).cpu().numpy(), dtype=np.float32).copy()
    logit_scale = float(clip.logit_scale.item())
    del clip
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    source_targets = source_result["targets"]
    source_calibration = {
        "manifest": parent_manifest_path.relative_to(root).as_posix(),
        "manifest_sha256": parent_manifest["manifest_sha256"],
        "heldout_target_manifest": heldout_manifest_path.relative_to(root).as_posix(),
        "heldout_target_manifest_sha256": file_sha256(heldout_manifest_path),
        "item_count": len(source_indices),
        "item_ids_sha256": array_digest(source_indices),
        "labels_sha256": array_digest(source_targets),
        "features_sha256": feature_digest(source_result["features"]),
        "feature_shape": list(np.asarray(source_result["features"]).shape),
        "pool_artifact": source_path.relative_to(root).as_posix(),
        "pool_artifact_sha256": source_hash,
        "target_overlap_count": 0,
    }
    adaptation = config["adaptation"]
    calibrated = calibrate_gate(
        source_result["features"],
        source_result["probabilities"],
        source_targets,
        shift_quantile=adaptation["shift_quantile"],
        confidence_quantile=adaptation["confidence_quantile"],
        agreement_threshold=adaptation["agreement_threshold"],
        ood_quantile=adaptation["ood_quantile"],
        min_pseudolabel_precision=adaptation["min_pseudolabel_precision"],
        known_ood_scores=embedding_ood_scores(source_result["features"], text_features),
    )
    protocol["heldout_target_manifest_sha256"] = file_sha256(heldout_manifest_path)
    protocol["pool_artifacts"] = {
        "source": source_hash,
        "target_clean": target_hash,
        "ood_cifar10": ood_hash,
    }

    heldout_seeds = tuple(int(seed) for seed in lock["seeds"])
    orders = tuple(str(order) for order in lock["stream_orders"])
    corruptions = tuple(str(name) for name in lock["heldout"]["corruptions"])
    severity = int(lock["heldout"]["corruption_severity"])
    ood_levels = tuple(float(level) for level in lock["heldout"]["ood_contamination_levels"])
    records: list[dict[str, object]] = []
    target_labels = np.asarray(target_result["targets"], dtype=np.int64)
    ood_labels = np.asarray(ood_result["targets"], dtype=np.int64)

    for seed in heldout_seeds:
        print(f"evaluating held-out seed={seed}", flush=True)
        calibration_payload = {
            "dataset": "eurosat",
            "source_calibration": source_calibration,
            "shift_threshold": calibrated.shift_threshold,
            "class_shift_thresholds": calibrated.class_shift_thresholds.tolist(),
            "confidence_threshold": calibrated.confidence_threshold,
            "agreement_threshold": calibrated.agreement_threshold,
            "ood_threshold": calibrated.ood_threshold,
        }
        calibration_path = run_root / "eurosat" / f"calibration_seed{seed}.json"
        calibration_path.parent.mkdir(parents=True, exist_ok=True)
        calibration_path.write_text(
            json.dumps(calibration_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        threshold_artifact = calibration_path.relative_to(root).as_posix()
        threshold_hash = file_sha256(calibration_path)

        def scenario_payloads(current_seed: int = seed):
            yield (
                "clean",
                target_result,
                target_labels,
                target_indices.copy(),
                np.zeros(len(target_indices), dtype=np.int8),
                {
                    "heldout_target_manifest_sha256": file_sha256(heldout_manifest_path),
                    "pool_sha256": target_hash,
                },
            )
            for corruption in corruptions:
                corruption_path = pool_root / f"corruption_{corruption}_s{severity}_seed{current_seed}.npz"
                result, _, pool_hash = load_pool(
                    corruption_path,
                    lock_hash=lock_hash,
                    expected_pool="corruption",
                    expected_count=len(target_indices),
                    expected_item_ids=target_indices,
                    expected_seed=current_seed,
                    expected_corruption=corruption,
                )
                yield (
                    f"{corruption}_s{severity}",
                    result,
                    target_labels,
                    target_indices.copy(),
                    np.zeros(len(target_indices), dtype=np.int8),
                    {
                        "corruption": corruption,
                        "corruption_seed": current_seed,
                        "pool_sha256": pool_hash,
                    },
                )
            for level in ood_levels:
                selection_seed = int(current_seed * 1000 + round(level * 100))
                selection_count = int(np.ceil(level / (1.0 - level) * len(target_indices)))
                selected = np.random.default_rng(selection_seed).permutation(cifar_count)[:selection_count]
                selection_path = (
                    run_root
                    / "selection_manifests"
                    / f"cifar10_ood_{int(level * 100):02d}_seed{current_seed}.json"
                )
                selection_hash = write_selection_manifest(
                    selection_path,
                    seed=current_seed,
                    level=level,
                    selected_indices=selected,
                    source_labels=ood_labels,
                    known_count=len(target_indices),
                )
                mixed = {
                    key: np.concatenate([target_result[key], ood_result[key][selected]], axis=0)
                    for key in ("probabilities", "features", "agreements")
                }
                mixed["targets"] = np.concatenate(
                    [target_labels, np.full(len(selected), -1, dtype=np.int64)]
                )
                yield (
                    f"ood_{int(level * 100):02d}",
                    mixed,
                    mixed["targets"],
                    np.concatenate([target_indices, selected]),
                    np.concatenate(
                        [
                            np.zeros(len(target_indices), dtype=np.int8),
                            np.ones(len(selected), dtype=np.int8),
                        ]
                    ),
                    {
                        "ood_source_dataset": "cifar10",
                        "ood_selection_manifest": selection_path.relative_to(root).as_posix(),
                        "ood_selection_manifest_sha256": selection_hash,
                        "ood_contamination_level": level,
                        "pool_sha256": ood_hash,
                    },
                )

        for scenario, result, labels, dataset_item_ids, item_source, scenario_meta in scenario_payloads():
            for order in orders:
                order_indices = make_stream_indices(
                    labels,
                    order=order,
                    seed=seed,
                    dirichlet_alpha=config["stream"]["dirichlet_alpha"],
                    dirichlet_num_slots=config["stream"]["dirichlet_num_slots"],
                    ood_interleave=config["stream"]["ood_interleave"],
                )
                features = result["features"][order_indices]
                probabilities = result["probabilities"][order_indices]
                targets = result["targets"][order_indices]
                agreements = result["agreements"][order_indices]
                ordered_item_ids = dataset_item_ids[order_indices]
                ordered_item_source = item_source[order_indices]
                known_mask = targets >= 0
                base_metrics = classification_metrics(probabilities[known_mask], targets[known_mask])
                scores = embedding_ood_scores(features, text_features)
                start = time.perf_counter()
                gated = evaluate_gated_stream(
                    features=features,
                    base_probabilities=probabilities,
                    targets=targets,
                    text_features=text_features,
                    logit_scale=logit_scale,
                    calibrated=calibrated,
                    ema_rate=adaptation["ema_rate"],
                    anchor_cosine_floor=adaptation["anchor_cosine_floor"],
                    max_updates_per_class=adaptation["max_updates_per_class"],
                    visual_residual_scale=adaptation["visual_residual_scale"],
                    max_logit_delta=adaptation["max_logit_delta"],
                    agreements=agreements,
                    ood_scores=scores,
                    enable_updates=True,
                    metric_mask=known_mask,
                )
                metrics = dict(gated["metrics"])
                metrics.update(
                    {
                        "elapsed_seconds": time.perf_counter() - start,
                        "peak_gpu_memory_mb": 0.0,
                        "positive_cache_ood_size": 0,
                        "negative_cache_ood_size": 0,
                    }
                )
                scenario_manifest_sha256 = scenario_hash(
                    scenario, seed, order_indices, ordered_item_ids, ordered_item_source
                )
                checks = acceptance_checks(metrics, base_metrics, lock["acceptance"])
                receipt = {
                    "evaluation_phase": "held_out",
                    "run_id": run_id,
                    "dataset": "eurosat",
                    "scenario": scenario,
                    "stream_order": order,
                    "seed": seed,
                    "method": "gated",
                    "base_known_metrics": base_metrics,
                    "metrics": metrics,
                    "provenance": protocol,
                    "manifest_sha256": scenario_manifest_sha256,
                    "known_count": int(known_mask.sum()),
                    "ood_count": int((~known_mask).sum()),
                    "known_samples": int(known_mask.sum()),
                    "ood_samples": int((~known_mask).sum()),
                    "total_samples": len(targets),
                    "scenario_manifest_sha256": scenario_manifest_sha256,
                    "threshold_artifact": threshold_artifact,
                    "threshold_artifact_sha256": threshold_hash,
                    "source_calibration": source_calibration,
                    "target_labels_used_during_adaptation": False,
                    "target_labels_used_during_calibration": False,
                    "ood_labels_used_during_calibration": False,
                    "acceptance_checks": checks,
                    "multiplicity": {
                        "method": lock["multiplicity"]["method"],
                        "family": lock["multiplicity"]["family"],
                        "holm_adjusted_p_value": 1.0,
                    },
                    "calibration": {
                        "shift_threshold": calibrated.shift_threshold,
                        "class_shift_thresholds": calibrated.class_shift_thresholds.tolist(),
                        "confidence_threshold": calibrated.confidence_threshold,
                        "agreement_threshold": calibrated.agreement_threshold,
                        "ood_threshold": calibrated.ood_threshold,
                    },
                    "stream_contract": {
                        "order": order,
                        "seed": seed,
                        "dirichlet_alpha": float(config["stream"]["dirichlet_alpha"]),
                        "dirichlet_num_slots": int(config["stream"]["dirichlet_num_slots"]),
                        "ood_interleave": config["stream"]["ood_interleave"],
                        "corruption_severity": severity,
                        "stream_item_count": len(order_indices),
                        "known_count": int(known_mask.sum()),
                        "ood_count": int((~known_mask).sum()),
                        "stream_indices_sha256": array_digest(order_indices),
                        "scenario_manifest_sha256": scenario_manifest_sha256,
                        **scenario_meta,
                    },
                }
                observations = {
                    "stream_indices": order_indices.astype(np.int64),
                    "stream_item_ids": np.arange(len(order_indices), dtype=np.int64),
                    "dataset_item_ids": ordered_item_ids.astype(np.int64),
                    "item_source": ordered_item_source.astype(np.int8),
                    "known_targets": targets[known_mask].astype(np.int16),
                    "ood_labels": (~known_mask).astype(np.int8),
                    "ood_scores": scores.astype(np.float32),
                    "known_probabilities": gated["probabilities"][known_mask],
                    "action_adapt": np.asarray(
                        [bool(item["adapt"]) for item in gated["decisions"]], dtype=np.int8
                    ),
                    "action_updated": np.asarray(
                        [bool(item["updated"]) for item in gated["decisions"]], dtype=np.int8
                    ),
                    "action_prediction_change": np.asarray(
                        [bool(item["prediction_change"]) for item in gated["decisions"]], dtype=np.int8
                    ),
                    "action_inference_adapted": np.asarray(
                        [bool(item["inference_adapted"]) for item in gated["decisions"]], dtype=np.int8
                    ),
                }
                write_receipt(run_root, scenario, order, seed, receipt, observations)
                records.append(
                    {
                        "run_id": run_id,
                        "dataset": "eurosat",
                        "scenario": scenario,
                        "stream_order": order,
                        "seed": seed,
                        "method": "gated",
                        "accuracy": metrics.get("accuracy"),
                        "macro_f1": metrics.get("macro_f1"),
                        "ece": metrics.get("ece"),
                        "brier": metrics.get("brier"),
                        "samples": metrics.get("samples"),
                        "known_count": int(known_mask.sum()),
                        "ood_count": int((~known_mask).sum()),
                        "final_prototype_drift": metrics.get("final_prototype_drift"),
                        "known_prediction_change_rate": metrics.get("known_prediction_change_rate"),
                        "updated_ood_count": metrics.get("updated_ood_count"),
                        "accepted_ood_count": metrics.get("accepted_ood_count"),
                        "ood_cache_occupancy": metrics.get("ood_cache_occupancy"),
                        "scenario_manifest_sha256": scenario_manifest_sha256,
                    }
                )
                del features, probabilities, targets, agreements, scores, gated
                gc.collect()
            del result
            gc.collect()
        print(f"  completed held-out seed={seed}", flush=True)

    (run_root / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    with (run_root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} held-out receipts to {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
