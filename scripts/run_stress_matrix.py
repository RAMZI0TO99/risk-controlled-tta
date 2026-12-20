"""Apply the locked five-seed protocol to corruption and OOD streams."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from rctta.config import load_config
from rctta.datasets import CorruptedDataset, load_dataset
from rctta.evaluate import encode_probabilities, evaluate_zero_shot
from rctta.metrics import classification_metrics
from rctta.model import FrozenCLIP
from rctta.provenance import (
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
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def prepare_dataset(
    dataset_name: str, clip: FrozenCLIP, config: dict, split_seed: int, manifest_dir: Path
) -> tuple:
    root = config["project"]["data_root"]
    if dataset_name == "oxford_iiit_pet":
        source_info = load_dataset(dataset_name, root, clip.preprocess, "trainval")
        target_info = load_dataset(dataset_name, root, clip.preprocess, "test")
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
    info = load_dataset(dataset_name, root, clip.preprocess)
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
    root: Path,
    dataset: str,
    scenario: str,
    order: str,
    seed: int,
    method: str,
    receipt: dict,
    observations: dict[str, np.ndarray] | None = None,
) -> None:
    path = root / "results" / "stress_matrix" / dataset / f"{scenario}_{order}_seed{seed}_{method}"
    path.mkdir(parents=True, exist_ok=True)
    receipt = dict(receipt)
    if observations is not None:
        observations_path = path / "observations.npz"
        receipt_provenance = dict(receipt.get("provenance", {}))
        receipt_provenance["observations_file"] = observations_path.name
        receipt_provenance["observations_sha256"] = save_npz_with_hash(observations_path, observations)
        receipt["provenance"] = receipt_provenance
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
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
    if not set(datasets).issubset(set(locked_datasets)):
        raise ValueError(f"Datasets must come from the evaluation lock: {locked_datasets}")
    if not set(orders).issubset(set(locked_orders)):
        raise ValueError(f"Stream orders must come from the evaluation lock: {locked_orders}")
    if not set(seeds).issubset(set(locked_seeds)):
        raise ValueError(f"Seeds must come from the evaluation lock: {locked_seeds}")
    corruptions = tuple(str(name) for name in lock["stress_streams"]["corruptions"])
    corruption_severity = int(lock["stress_streams"]["corruption_severity"])
    ood_levels = tuple(float(level) for level in lock["stress_streams"]["ood_contamination_levels"])
    protocol = receipt_provenance(lock=lock, root=root, config_path=config_path)
    split_seed = int(config["datasets"]["split_seed"])
    manifest_dir = root / "configs" / "splits"
    records: list[dict[str, object]] = []
    total = len(datasets) * len(seeds)
    completed = 0
    for dataset_name in datasets:
        for seed in seeds:
            completed += 1
            print(f"[{completed}/{total}] encoding stress inputs {dataset_name} seed={seed}", flush=True)
            clip = FrozenCLIP.load(
                model_name=config["model"]["name"],
                pretrained=config["model"]["pretrained"],
                device=config["model"]["device"],
                precision=config["model"]["precision"],
                force_quick_gelu=config["model"]["force_quick_gelu"],
                cache_dir="D:/Aenv/pro 4/.cache/open_clip",
            )
            source_dataset, source_indices, target_dataset, target_indices, target_labels, class_names = (
                prepare_dataset(dataset_name, clip, config, split_seed, manifest_dir)
            )
            source_result = evaluate_zero_shot(
                clip, source_dataset, source_indices, class_names, compute_agreement=True
            )
            clean_target = evaluate_zero_shot(
                clip, target_dataset, target_indices, class_names, compute_agreement=True
            )
            if args.limit is not None:
                target_labels = target_labels[: args.limit]
                for key in ("probabilities", "targets", "features", "agreements"):
                    clean_target[key] = clean_target[key][: args.limit]
            text_features = clip.encode_text(class_names)
            ood_name = "eurosat" if dataset_name == "oxford_iiit_pet" else "oxford_iiit_pet"
            ood_split = "test" if ood_name == "oxford_iiit_pet" else None
            ood_info = load_dataset(ood_name, config["project"]["data_root"], clip.preprocess, ood_split)
            ood_encoded = encode_probabilities(
                clip,
                ood_info.dataset,
                np.arange(len(ood_info.labels), dtype=np.int64),
                text_features,
                compute_agreement=True,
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
                known_ood_scores=embedding_ood_scores(
                    source_result["features"], text_features.cpu().numpy()
                ),
            )
            text_numpy = text_features.cpu().numpy()
            scenarios: list[tuple[str, dict, np.ndarray]] = []
            for corruption in corruptions:
                raw_target = load_dataset(dataset_name, config["project"]["data_root"], None, "test" if dataset_name == "oxford_iiit_pet" else None)
                corrupted_dataset = CorruptedDataset(
                    raw_target.dataset,
                    clip.preprocess,
                    corruption,
                    corruption_severity,
                    seed,
                )
                corrupted = evaluate_zero_shot(
                    clip, corrupted_dataset, target_indices, class_names, compute_agreement=True
                )
                scenarios.append((f"{corruption}_s{corruption_severity}", corrupted, target_labels))
            for level in ood_levels:
                known_count = len(clean_target["targets"])
                ood_count = int(np.ceil(level / (1.0 - level) * known_count))
                rng = np.random.default_rng(seed + int(level * 1000) + (0 if dataset_name == "oxford_iiit_pet" else 10000))
                selected = rng.permutation(len(ood_encoded["targets"]))[:ood_count]
                mixed = {
                    key: np.concatenate([clean_target[key], ood_encoded[key][selected]], axis=0)
                    for key in ("probabilities", "features", "agreements")
                }
                mixed["targets"] = np.concatenate(
                    [clean_target["targets"], np.full(len(selected), -1, dtype=np.int64)]
                )
                scenarios.append((f"ood_{int(level * 100):02d}", mixed, mixed["targets"]))
            for scenario, result, labels in scenarios:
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
                    known_mask = targets >= 0
                    base_metrics = classification_metrics(probabilities[known_mask], targets[known_mask])
                    scores = embedding_ood_scores(features, text_numpy)
                    ood_result = ood_metrics(scores, (~known_mask).astype(np.int64)) if scenario.startswith("ood_") else {}
                    tda = evaluate_tda_stream(
                        dataset_name=dataset_name,
                        features=features,
                        targets=targets,
                        text_features=text_numpy,
                        logit_scale=float(clip.logit_scale.item()),
                        metric_mask=known_mask,
                    )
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
                    common = {
                        "dataset": dataset_name,
                        "scenario": scenario,
                        "stream_order": order,
                        "seed": seed,
                        "base_known_metrics": base_metrics,
                        "provenance": protocol,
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
                        },
                        **ood_result,
                    }
                    observations_base = {
                        "known_targets": targets[known_mask].astype(np.int16),
                        "ood_labels": (~known_mask).astype(np.int8),
                        "ood_scores": scores.astype(np.float32),
                    }
                    write_receipt(
                        root,
                        dataset_name,
                        scenario,
                        order,
                        seed,
                        "tda",
                        {**common, "method": "tda", "metrics": tda.metrics},
                        {**observations_base, "known_probabilities": tda["probabilities"][known_mask]},
                    )
                    write_receipt(
                        root,
                        dataset_name,
                        scenario,
                        order,
                        seed,
                        "gated",
                        {**common, "method": "gated", "metrics": gated["metrics"]},
                        {**observations_base, "known_probabilities": gated["probabilities"][known_mask]},
                    )
                    for method, metrics in (("tda", tda.metrics), ("gated", gated["metrics"])):
                        record = {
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
                        }
                        record.update(
                            {field: metrics.get(field) for field in SUMMARY_TELEMETRY_FIELDS}
                        )
                        records.append(record)
            print(f"  completed {dataset_name} {scenario}", flush=True)
    output = root / "results" / "stress_matrix" / ("_".join(str(seed) for seed in seeds))
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} stress receipts to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

