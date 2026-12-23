"""Apply the locked development protocol to clean, corruption, and OOD streams."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from rctta.config import load_config
from rctta.datasets import CorruptedDataset, load_dataset
from rctta.evaluate import encode_probabilities, evaluate_zero_shot
from rctta.metrics import classification_metrics
from rctta.model import FrozenCLIP
from rctta.protocol import verify_ood_selection_manifest, verify_pet_split_manifest
from rctta.provenance import (
    canonical_hash,
    config_sha256,
    file_sha256,
    loaded_yaml,
    receipt_provenance,
    save_npz_with_hash,
    verify_lock_provenance,
)
from rctta.splits import get_or_create_stratified_split
from rctta.stream_eval import (
    GATED_ACTION_METRICS,
    calibrate_gate,
    embedding_ood_scores,
    evaluate_gated_stream,
)
from rctta.streams import make_stream_indices
from rctta.tta_vlm_adapter import TDA_TELEMETRY_FIELDS, evaluate_tda_stream

SUMMARY_TELEMETRY_FIELDS = tuple(dict.fromkeys(GATED_ACTION_METRICS + TDA_TELEMETRY_FIELDS))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--orders", nargs="+")
    parser.add_argument("--run-id")
    parser.add_argument("--limit", type=int, help="Rejected for locked runs")
    return parser.parse_args()


def _array_digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def _feature_digest(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    return hashlib.sha256(array.tobytes()).hexdigest()


def prepare_dataset(
    dataset_name: str, clip: FrozenCLIP, config: dict, split_seed: int, manifest_dir: Path
) -> tuple:
    root = config["project"]["data_root"]
    if dataset_name == "oxford_iiit_pet":
        source_info = load_dataset(dataset_name, root, clip.preprocess, "trainval", download=False)
        target_info = load_dataset(dataset_name, root, clip.preprocess, "test", download=False)
        split_manifest = manifest_dir / "oxford_iiit_pet_split.json"
        verify_pet_split_manifest(
            split_manifest,
            source_count=len(source_info.labels),
            target_count=len(target_info.labels),
            source_labels_sha256=_array_digest(np.asarray(source_info.labels, dtype=np.int64)),
            target_labels_sha256=_array_digest(np.asarray(target_info.labels, dtype=np.int64)),
        )
        source_indices = np.arange(len(source_info.labels), dtype=np.int64)
        target_indices = np.arange(len(target_info.labels), dtype=np.int64)
        return (
            source_info.dataset,
            source_indices,
            target_info.dataset,
            target_indices,
            np.asarray(target_info.labels, dtype=np.int64),
            source_info.class_names,
        )
    info = load_dataset(dataset_name, root, clip.preprocess, download=False)
    source_indices, target_indices, _, _ = get_or_create_stratified_split(
        manifest_dir / f"{dataset_name}_split.json",
        dataset=dataset_name,
        labels=info.labels,
        calibration_fraction=config["datasets"]["calibration_fraction"],
        target_fraction=config["datasets"]["target_fraction"],
        split_seed=split_seed,
    )
    return (
        info.dataset,
        source_indices,
        info.dataset,
        target_indices,
        np.asarray([info.labels[index] for index in target_indices], dtype=np.int64),
        info.class_names,
    )


def ood_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if len(np.unique(labels)) < 2:
        return {"ood_auroc": float("nan"), "ood_fpr95": float("nan")}
    fpr, tpr, _ = roc_curve(labels, scores)
    at_95 = np.flatnonzero(tpr >= 0.95)
    fpr95 = float(fpr[at_95[0]]) if len(at_95) else 1.0
    return {"ood_auroc": float(roc_auc_score(labels, scores)), "ood_fpr95": fpr95}


def write_receipt(
    run_root: Path,
    dataset: str,
    scenario: str,
    order: str,
    seed: int,
    method: str,
    receipt: dict,
    observations: dict[str, np.ndarray],
) -> None:
    path = run_root / dataset / f"{scenario}_{order}_seed{seed}_{method}"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable receipt directory: {path}")
    path.mkdir(parents=True, exist_ok=False)
    observations_path = path / "observations.npz"
    receipt = dict(receipt)
    receipt_provenance = dict(receipt.get("provenance", {}))
    receipt_provenance["observations_file"] = observations_path.name
    receipt_provenance["observations_sha256"] = save_npz_with_hash(observations_path, observations)
    receipt["provenance"] = receipt_provenance
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def _timed_metrics(callable_object):
    start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = callable_object()
    elapsed = time.perf_counter() - start
    peak = float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
    return result, {"elapsed_seconds": elapsed, "peak_gpu_memory_mb": peak}


def _scenario_hash(
    dataset: str,
    scenario: str,
    seed: int,
    order_indices: np.ndarray,
    dataset_item_ids: np.ndarray,
    item_source: np.ndarray,
) -> str:
    return canonical_hash(
        {
            "dataset": dataset,
            "scenario": scenario,
            "seed": seed,
            "order_indices": np.asarray(order_indices, dtype=np.int64).tolist(),
            "dataset_item_ids": np.asarray(dataset_item_ids, dtype=np.int64).tolist(),
            "item_source": np.asarray(item_source, dtype=np.int8).tolist(),
        }
    )


def _decision_arrays(method: str, decisions: list[dict]) -> dict[str, np.ndarray]:
    if method == "gated":
        return {
            "action_adapt": np.asarray([bool(item["adapt"]) for item in decisions], dtype=np.int8),
            "action_updated": np.asarray([bool(item["updated"]) for item in decisions], dtype=np.int8),
            "action_prediction_change": np.asarray(
                [bool(item["prediction_change"]) for item in decisions], dtype=np.int8
            ),
            "action_inference_adapted": np.asarray(
                [bool(item["inference_adapted"]) for item in decisions], dtype=np.int8
            ),
        }
    return {
        "action_positive_inserted": np.asarray(
            [bool(item["positive_inserted"]) for item in decisions], dtype=np.int8
        ),
        "action_negative_inserted": np.asarray(
            [bool(item["negative_inserted"]) for item in decisions], dtype=np.int8
        ),
        "action_positive_evicted": np.asarray(
            [bool(item["positive_evicted"]) for item in decisions], dtype=np.int8
        ),
        "action_negative_evicted": np.asarray(
            [bool(item["negative_evicted"]) for item in decisions], dtype=np.int8
        ),
    }


def _prepare_dataset_cache(
    dataset_name: str,
    config: dict,
    config_path: Path,
    root: Path,
    split_seed: int,
    manifest_dir: Path,
) -> dict[str, object]:
    """Encode seed-invariant pools once while retaining seed-specific corruption streams."""

    cache_root = root / ".cache" / "stress_pool_encodes_v0.2.0" / dataset_name
    cache_root.mkdir(parents=True, exist_ok=True)
    ood_name = "eurosat" if dataset_name == "oxford_iiit_pet" else "oxford_iiit_pet"
    ood_split = "test" if ood_name == "oxford_iiit_pet" else None

    def load_pool(path: Path) -> dict[str, np.ndarray]:
        with np.load(path) as encoded:
            return {key: np.asarray(encoded[key]).copy() for key in encoded.files}

    cached_paths = {pool: cache_root / f"{pool}.npz" for pool in ("source", "clean", "ood")}
    manifest_path = cache_root / "manifest.json"
    split_manifest_path = manifest_dir / f"{dataset_name}_split.json"
    expected_config_sha = config_sha256(config_path)
    expected_split_sha = file_sha256(split_manifest_path)
    has_any_cache = manifest_path.exists() or any(path.exists() for path in cached_paths.values())

    def encode_pool(pool: str) -> dict[str, np.ndarray]:
        output = cache_root / f"{pool}.npz"
        if output.exists():
            output.unlink()
        command_prefix = [
            sys.executable,
            str(root / "scripts" / "encode_pool_cache.py"),
            "--dataset",
            dataset_name,
            "--pool",
            pool,
            "--config",
            str(config_path),
            "--split-seed",
            str(split_seed),
            "--manifest-dir",
            str(manifest_dir),
        ]
        if pool != "ood":
            command = [*command_prefix, "--output", str(output)]
            subprocess.run(command, cwd=root, check=True)
            with np.load(output) as encoded:
                return {key: np.asarray(encoded[key]).copy() for key in encoded.files}
        chunks: list[dict[str, np.ndarray]] = []
        for start in range(0, ood_count, 1024):
            stop = min(start + 1024, ood_count)
            chunk_output = cache_root / f"ood_{start:06d}.npz"
            if chunk_output.exists():
                chunk_output.unlink()
            command = [
                *command_prefix,
                "--class-names",
                *class_names_for_ood,
                "--start",
                str(start),
                "--stop",
                str(stop),
                "--output",
                str(chunk_output),
            ]
            subprocess.run(command, cwd=root, check=True)
            with np.load(chunk_output) as encoded:
                chunks.append({key: np.asarray(encoded[key]).copy() for key in encoded.files})
            chunk_output.unlink()
        merged = {
            key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
            for key in ("probabilities", "features", "targets", "agreements")
        }
        np.savez_compressed(output, **merged)
        return merged

    if has_any_cache:
        if not manifest_path.is_file() or not all(path.is_file() for path in cached_paths.values()):
            raise ValueError(
                f"Incomplete stress pool cache in {cache_root}; regenerate with scripts/prepare_pool_cache.py"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset") != dataset_name or int(manifest.get("split_seed", -1)) != int(split_seed):
            raise ValueError(f"Stress pool cache identity mismatch in {manifest_path}")
        if manifest.get("config_sha256") != expected_config_sha:
            raise ValueError(f"Stress pool cache config_sha256 mismatch in {manifest_path}")
        if manifest.get("split_manifest_sha256") != expected_split_sha:
            raise ValueError(f"Stress pool cache split_manifest_sha256 mismatch in {manifest_path}")
        if manifest.get("compute_agreement") is not True:
            raise ValueError(f"Stress pool cache must record compute_agreement=True in {manifest_path}")
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise ValueError(f"Stress pool cache manifest is missing files mapping: {manifest_path}")
        for pool_name, path in cached_paths.items():
            if file_sha256(path) != files.get(f"{pool_name}.npz"):
                raise ValueError(f"Stress pool cache SHA-256 mismatch for {path}")
        source_result = load_pool(cached_paths["source"])
        clean_target = load_pool(cached_paths["clean"])
        ood_encoded = load_pool(cached_paths["ood"])
    else:
        target_split = "test" if dataset_name == "oxford_iiit_pet" else None
        class_names_for_ood = load_dataset(
            dataset_name, config["project"]["data_root"], None, target_split, download=False
        ).class_names
        ood_count = len(
            load_dataset(ood_name, config["project"]["data_root"], None, ood_split, download=False).labels
        )
        source_result = encode_pool("source")
        clean_target = encode_pool("clean")
        ood_encoded = encode_pool("ood")
        manifest = {
            "schema_version": 2,
            "dataset": dataset_name,
            "split_seed": split_seed,
            "config_sha256": expected_config_sha,
            "split_manifest": split_manifest_path.relative_to(root).as_posix(),
            "split_manifest_sha256": expected_split_sha,
            "compute_agreement": True,
            "source_count": int(source_result["targets"].shape[0]),
            "clean_count": int(clean_target["targets"].shape[0]),
            "ood_count": int(ood_encoded["targets"].shape[0]),
            "files": {
                f"{pool_name}.npz": file_sha256(path)
                for pool_name, path in cached_paths.items()
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    # A final model instance serves only stream evaluation. The pool workers
    # have exited, so their OpenCLIP allocators cannot accumulate in this process.
    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir=root / ".cache" / "open_clip",
    )
    source_dataset, source_indices, target_dataset, target_indices, target_labels, class_names = (
        prepare_dataset(dataset_name, clip, config, split_seed, manifest_dir)
    )
    text_features = clip.encode_text(class_names)
    text_numpy = np.asarray(text_features.cpu().numpy(), dtype=np.float32).copy()
    ood_info = load_dataset(
        ood_name, config["project"]["data_root"], clip.preprocess, ood_split, download=False
    )
    adaptation = config["adaptation"]
    calibrated = calibrate_gate(
        source_result["features"],
        source_result["probabilities"],
        source_result["targets"],
        shift_quantile=adaptation["shift_quantile"],
        confidence_quantile=adaptation["confidence_quantile"],
        agreement_threshold=adaptation["agreement_threshold"],
        ood_quantile=adaptation["ood_quantile"],
        min_pseudolabel_precision=adaptation["min_pseudolabel_precision"],
        known_ood_scores=embedding_ood_scores(source_result["features"], text_numpy),
    )
    source_manifest = manifest_dir / f"{dataset_name}_split.json"
    source_calibration = {
        "manifest": source_manifest.relative_to(root).as_posix(),
        "manifest_sha256": file_sha256(source_manifest),
        "item_count": len(source_indices),
        "item_ids_sha256": _array_digest(source_indices),
        "labels_sha256": _array_digest(source_result["targets"]),
        "features_sha256": _feature_digest(source_result["features"]),
        "feature_shape": list(np.asarray(source_result["features"]).shape),
        "target_overlap_count": 0,
    }
    return {
        "clip": clip,
        "source_dataset": source_dataset,
        "source_indices": source_indices,
        "target_dataset": target_dataset,
        "target_indices": target_indices,
        "target_labels": target_labels,
        "class_names": class_names,
        "source_result": source_result,
        "clean_target": clean_target,
        "text_features": text_features,
        "text_numpy": text_numpy,
        "ood_name": ood_name,
        "ood_info": ood_info,
        "ood_encoded": ood_encoded,
        "calibrated": calibrated,
        "source_calibration": source_calibration,
    }


def _encode_pool_in_chunks(
    clip: FrozenCLIP,
    dataset: object,
    indices: np.ndarray,
    text_features: torch.Tensor,
    *,
    chunk_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Encode a large pool in bounded chunks to avoid transient allocator growth."""

    chunks: list[dict[str, np.ndarray]] = []
    index_array = np.asarray(indices, dtype=np.int64)
    for start in range(0, len(index_array), chunk_size):
        stop = min(start + chunk_size, len(index_array))
        chunks.append(
            encode_probabilities(
                clip,
                dataset,
                index_array[start:stop],
                text_features,
                compute_agreement=True,
            )
        )
        gc.collect()
    return {
        key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
        for key in ("probabilities", "features", "targets", "agreements")
    }


def main() -> int:
    args = parse_args()
    if args.limit is not None:
        raise ValueError("--limit is not permitted for a locked stress run")
    root = Path(__file__).parents[1]
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = load_config(config_path)
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    lock = loaded_yaml(lock_path)
    verify_lock_provenance(lock, root=root, config_path=config_path)
    locked_datasets = tuple(str(dataset) for dataset in lock["datasets"])
    locked_orders = tuple(str(order) for order in lock["stream_orders"])
    locked_seeds = tuple(int(seed) for seed in lock["seeds"])
    datasets = tuple(args.datasets) if args.datasets is not None else locked_datasets
    orders = tuple(args.orders) if args.orders is not None else locked_orders
    seeds = tuple(args.seeds) if args.seeds is not None else locked_seeds
    if set(datasets) != set(locked_datasets) or set(orders) != set(locked_orders) or set(seeds) != set(locked_seeds):
        raise ValueError("Locked runs must use the complete dataset, order, and seed sets")
    corruptions = tuple(str(name) for name in lock["stress_streams"]["corruptions"])
    corruption_severity = int(lock["stress_streams"]["corruption_severity"])
    ood_levels = tuple(float(level) for level in lock["stress_streams"]["ood_contamination_levels"])
    protocol = receipt_provenance(lock=lock, root=root, config_path=config_path)
    split_seed = int(config["datasets"]["split_seed"])
    manifest_dir = root / "configs" / "splits"
    run_id = args.run_id or f"{'_'.join(str(seed) for seed in seeds)}_{lock['provenance']['lock_sha256'][:12]}"
    if Path(run_id).name != run_id:
        raise ValueError("run_id must be a single directory name")
    run_root = root / "results" / "stress_matrix" / run_id
    if run_root.exists():
        raise FileExistsError(f"Refusing to overwrite immutable run directory: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)
    def record_uncaught_exception(exc_type, exc_value, exc_traceback):
        (run_root / "uncaught_exception.txt").write_text(
            "".join(traceback.format_exception(exc_type, exc_value, exc_traceback)), encoding="utf-8"
        )
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = record_uncaught_exception
    protocol["run_id"] = run_id
    records: list[dict[str, object]] = []
    total = len(datasets) * len(seeds)
    completed = 0
    adaptation = config["adaptation"]
    dataset_cache: dict[str, dict[str, object]] = {}
    for dataset_name in datasets:
        for seed in seeds:
            completed += 1
            print(f"[{completed}/{total}] encoding stress inputs {dataset_name} seed={seed}", flush=True)
            cached = dataset_cache.get(dataset_name)
            if cached is None:
                cached = _prepare_dataset_cache(
                    dataset_name, config, config_path, root, split_seed, manifest_dir
                )
                dataset_cache[dataset_name] = cached
            clip = cached["clip"]
            target_indices = cached["target_indices"]
            target_labels = cached["target_labels"]
            class_names = cached["class_names"]
            clean_target = cached["clean_target"]
            text_numpy = cached["text_numpy"]
            ood_name = cached["ood_name"]
            ood_info = cached["ood_info"]
            ood_encoded = cached["ood_encoded"]
            calibrated = cached["calibrated"]
            source_calibration = cached["source_calibration"]
            calibration_payload = {
                "dataset": dataset_name,
                "source_calibration": source_calibration,
                "shift_threshold": calibrated.shift_threshold,
                "class_shift_thresholds": calibrated.class_shift_thresholds.tolist(),
                "confidence_threshold": calibrated.confidence_threshold,
                "agreement_threshold": calibrated.agreement_threshold,
                "ood_threshold": calibrated.ood_threshold,
            }
            calibration_dir = run_root / dataset_name
            calibration_dir.mkdir(parents=True, exist_ok=True)
            threshold_artifact_path = calibration_dir / f"calibration_seed{seed}.json"
            if threshold_artifact_path.exists():
                raise FileExistsError(f"Refusing to overwrite threshold artifact: {threshold_artifact_path}")
            threshold_artifact_path.write_text(
                json.dumps(calibration_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            threshold_artifact = threshold_artifact_path.relative_to(root).as_posix()
            threshold_artifact_sha256 = file_sha256(threshold_artifact_path)
            scenarios: list[tuple[str, dict, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]] = [
                (
                    "clean",
                    clean_target,
                    target_labels,
                    target_indices.copy(),
                    np.zeros(len(target_indices), dtype=np.int8),
                    {},
                )
            ]
            for corruption in corruptions:
                raw_target = load_dataset(
                    dataset_name,
                    config["project"]["data_root"],
                    None,
                    "test" if dataset_name == "oxford_iiit_pet" else None,
                    download=False,
                )
                corrupted_dataset = CorruptedDataset(
                    raw_target.dataset, clip.preprocess, corruption, corruption_severity, seed
                )
                corrupted = evaluate_zero_shot(
                    clip, corrupted_dataset, target_indices, class_names, compute_agreement=True
                )
                scenarios.append(
                    (
                        f"{corruption}_s{corruption_severity}",
                        corrupted,
                        target_labels,
                        target_indices.copy(),
                        np.zeros(len(target_indices), dtype=np.int8),
                        {"corruption": corruption, "corruption_seed": seed},
                    )
                )
            for level in ood_levels:
                selection_path = root / "configs" / "ood_selections" / (
                    f"{dataset_name}_ood_{int(level * 100):02d}_seed{seed}.json"
                )
                source_labels = np.asarray(ood_info.labels, dtype=np.int64)
                selection = verify_ood_selection_manifest(
                    selection_path,
                    target_dataset=dataset_name,
                    source_dataset=ood_name,
                    source_count=len(source_labels),
                    source_labels_sha256=_array_digest(source_labels),
                    level=level,
                    known_count=len(clean_target["targets"]),
                )
                mixed = {
                    key: np.concatenate([clean_target[key], ood_encoded[key][selection]], axis=0)
                    for key in ("probabilities", "features", "agreements")
                }
                mixed["targets"] = np.concatenate(
                    [clean_target["targets"], np.full(len(selection), -1, dtype=np.int64)]
                )
                scenarios.append(
                    (
                        f"ood_{int(level * 100):02d}",
                        mixed,
                        mixed["targets"],
                        np.concatenate([target_indices, selection]),
                        np.concatenate(
                            [np.zeros(len(target_indices), dtype=np.int8), np.ones(len(selection), dtype=np.int8)]
                        ),
                        {
                            "ood_source_dataset": ood_name,
                            "ood_selection_manifest": selection_path.relative_to(root).as_posix(),
                            "ood_selection_manifest_sha256": file_sha256(selection_path),
                            "ood_contamination_level": level,
                        },
                    )
                )
            for scenario, result, labels, dataset_item_ids, item_source, scenario_meta in scenarios:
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
                    scores = embedding_ood_scores(features, text_numpy)
                    ood_result = ood_metrics(scores, (~known_mask).astype(np.int64)) if scenario.startswith("ood_") else {}
                    tda_start = time.perf_counter()
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    tda = evaluate_tda_stream(
                        dataset_name=dataset_name,
                        features=features,
                        targets=targets,
                        text_features=text_numpy,
                        logit_scale=float(clip.logit_scale.item()),
                        metric_mask=known_mask,
                    )
                    tda_timing = {
                        "elapsed_seconds": time.perf_counter() - tda_start,
                        "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated() / (1024**2))
                        if torch.cuda.is_available()
                        else 0.0,
                    }
                    gated_start = time.perf_counter()
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    gated = evaluate_gated_stream(
                        features=features,
                        base_probabilities=probabilities,
                        targets=targets,
                        text_features=text_numpy,
                        logit_scale=float(clip.logit_scale.item()),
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
                    gated_timing = {
                        "elapsed_seconds": time.perf_counter() - gated_start,
                        "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated() / (1024**2))
                        if torch.cuda.is_available()
                        else 0.0,
                    }
                    scenario_manifest_sha256 = _scenario_hash(
                        dataset_name, scenario, seed, order_indices, ordered_item_ids, ordered_item_source
                    )
                    common = {
                        "evaluation_phase": "development",
                        "run_id": run_id,
                        "dataset": dataset_name,
                        "scenario": scenario,
                        "stream_order": order,
                        "seed": seed,
                        "base_known_metrics": base_metrics,
                        "provenance": protocol,
                        "manifest_sha256": scenario_manifest_sha256,
                        "known_count": int(known_mask.sum()),
                        "ood_count": int((~known_mask).sum()),
                        "scenario_manifest_sha256": scenario_manifest_sha256,
                        "threshold_artifact": threshold_artifact,
                        "threshold_artifact_sha256": threshold_artifact_sha256,
                        "source_calibration": source_calibration,
                        "target_labels_used_during_adaptation": False,
                        "target_labels_used_during_calibration": False,
                        "ood_labels_used_during_calibration": False,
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
                            "corruption_severity": corruption_severity,
                            "stream_item_count": len(order_indices),
                            "known_count": int(known_mask.sum()),
                            "ood_count": int((~known_mask).sum()),
                            "stream_indices_sha256": _array_digest(order_indices),
                            "scenario_manifest_sha256": scenario_manifest_sha256,
                            **scenario_meta,
                        },
                        **ood_result,
                    }
                    observations_base = {
                        "stream_indices": order_indices.astype(np.int64),
                        "stream_item_ids": np.arange(len(order_indices), dtype=np.int64),
                        "dataset_item_ids": ordered_item_ids.astype(np.int64),
                        "item_source": ordered_item_source.astype(np.int8),
                        "known_targets": targets[known_mask].astype(np.int16),
                        "ood_labels": (~known_mask).astype(np.int8),
                        "ood_scores": scores.astype(np.float32),
                    }
                    tda_metrics = dict(tda.metrics)
                    tda_metrics.update(tda_timing)
                    gated_metrics = dict(gated["metrics"])
                    gated_metrics.update(gated_timing)
                    tda_actions = {
                        "action_positive_inserted": np.asarray(
                            [bool(item["positive_inserted"]) for item in tda.decisions], dtype=np.int8
                        ),
                        "action_negative_inserted": np.asarray(
                            [bool(item["negative_inserted"]) for item in tda.decisions], dtype=np.int8
                        ),
                        "action_positive_evicted": np.asarray(
                            [bool(item["positive_evicted"]) for item in tda.decisions], dtype=np.int8
                        ),
                        "action_negative_evicted": np.asarray(
                            [bool(item["negative_evicted"]) for item in tda.decisions], dtype=np.int8
                        ),
                    }
                    gated_actions = {
                        "action_adapt": np.asarray([bool(item["adapt"]) for item in gated["decisions"]], dtype=np.int8),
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
                    write_receipt(
                        run_root,
                        dataset_name,
                        scenario,
                        order,
                        seed,
                        "tda",
                        {**common, "method": "tda", "metrics": tda_metrics},
                        {**observations_base, "known_probabilities": tda.probabilities[known_mask], **tda_actions},
                    )
                    write_receipt(
                        run_root,
                        dataset_name,
                        scenario,
                        order,
                        seed,
                        "gated",
                        {**common, "method": "gated", "metrics": gated_metrics},
                        {**observations_base, "known_probabilities": gated["probabilities"][known_mask], **gated_actions},
                    )
                    for method, metrics in (("tda", tda_metrics), ("gated", gated_metrics)):
                        record = {
                            "run_id": run_id,
                            "dataset": dataset_name,
                            "scenario": scenario,
                            "stream_order": order,
                            "seed": seed,
                            "method": method,
                            "accuracy": metrics.get("accuracy"),
                            "macro_f1": metrics.get("macro_f1"),
                            "ece": metrics.get("ece"),
                            "brier": metrics.get("brier"),
                            "ood_auroc": ood_result.get("ood_auroc"),
                            "ood_fpr95": ood_result.get("ood_fpr95"),
                            "adaptation_rate": metrics.get("adaptation_rate"),
                            "update_rate": metrics.get("update_rate"),
                            "prediction_change_rate": metrics.get("prediction_change_rate"),
                            "positive_cache_size": metrics.get("positive_cache_size"),
                            "negative_cache_size": metrics.get("negative_cache_size"),
                            "samples": metrics.get("samples"),
                            "final_prototype_drift": metrics.get("final_prototype_drift"),
                            "elapsed_seconds": metrics.get("elapsed_seconds"),
                            "peak_gpu_memory_mb": metrics.get("peak_gpu_memory_mb"),
                            "known_count": int(known_mask.sum()),
                            "ood_count": int((~known_mask).sum()),
                            "scenario_manifest_sha256": scenario_manifest_sha256,
                            "threshold_artifact_sha256": threshold_artifact_sha256,
                        }
                        record.update({field: metrics.get(field) for field in SUMMARY_TELEMETRY_FIELDS})
                        records.append(record)
            print(f"  completed {dataset_name} seed={seed}", flush=True)
        dataset_cache.pop(dataset_name, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    (run_root / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    with (run_root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} stress receipts to {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
