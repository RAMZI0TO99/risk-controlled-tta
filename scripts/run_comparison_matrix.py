"""Run matched TDA and gated comparisons with shared encoded features."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rctta.config import load_config
from rctta.datasets import load_dataset
from rctta.evaluate import evaluate_zero_shot
from rctta.metrics import classification_metrics
from rctta.model import FrozenCLIP
from rctta.provenance import loaded_yaml, receipt_provenance, verify_lock_provenance
from rctta.splits import get_or_create_stratified_split
from rctta.stream_eval import calibrate_gate, embedding_ood_scores, evaluate_gated_stream
from rctta.streams import make_stream_indices
from rctta.tta_vlm_adapter import evaluate_tda_stream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--orders", nargs="+")
    return parser.parse_args()


def prepare_dataset(
    dataset_name: str, clip: FrozenCLIP, config: dict, split_seed: int, manifest_dir: Path
) -> tuple:
    root = config["project"]["data_root"]
    if dataset_name == "oxford_iiit_pet":
        source_info = load_dataset(dataset_name, root, clip.preprocess, "trainval", download=False)
        target_info = load_dataset(dataset_name, root, clip.preprocess, "test", download=False)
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


def write_receipt(
    root: Path,
    dataset: str,
    order: str,
    seed: int,
    method: str,
    receipt: dict,
    decisions: list[dict] | None = None,
) -> None:
    if method == "tda":
        path = root / "results" / "tta_vlm" / dataset / f"tda_{order}_clean_seed{seed}"
    else:
        path = root / "results" / "gated" / dataset / f"gated_{order}_clean_seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if decisions is not None:
        (path / "decisions.json").write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")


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
    protocol = receipt_provenance(lock=lock, root=root, config_path=config_path)
    split_seed = int(config["datasets"]["split_seed"])
    manifest_dir = root / "configs" / "splits"
    records: list[dict[str, object]] = []
    total = len(datasets) * len(seeds)
    completed = 0
    for dataset_name in datasets:
        for seed in seeds:
            completed += 1
            print(f"[{completed}/{total}] encoding {dataset_name} seed={seed}", flush=True)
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
            source_result = evaluate_zero_shot(
                clip, source_dataset, source_indices, class_names, compute_agreement=True
            )
            target_result = evaluate_zero_shot(
                clip, target_dataset, target_indices, class_names, compute_agreement=True
            )
            if args.limit is not None:
                target_labels = target_labels[: args.limit]
                for key in ("probabilities", "targets", "features", "agreements"):
                    target_result[key] = target_result[key][: args.limit]
                target_result["metrics"] = classification_metrics(
                    target_result["probabilities"], target_result["targets"]
                )
            text_features = clip.encode_text(class_names)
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
            text_features_numpy = text_features.cpu().numpy()
            for order in orders:
                stream_indices = make_stream_indices(
                    target_labels,
                    order=order,
                    seed=seed,
                    dirichlet_alpha=config["stream"]["dirichlet_alpha"],
                    dirichlet_num_slots=config["stream"]["dirichlet_num_slots"],
                    ood_interleave=config["stream"]["ood_interleave"],
                )
                features = target_result["features"][stream_indices]
                probabilities = target_result["probabilities"][stream_indices]
                targets = target_result["targets"][stream_indices]
                agreements = target_result["agreements"][stream_indices]
                base_metrics = classification_metrics(probabilities, targets)
                tda = evaluate_tda_stream(
                    dataset_name=dataset_name,
                    features=features,
                    targets=targets,
                    text_features=text_features_numpy,
                    logit_scale=float(clip.logit_scale.item()),
                )
                tda_receipt = {
                    "dataset": dataset_name,
                    "baseline": "TTA-VLM-TDA",
                    "stream_order": order,
                    "corruption": "none",
                    "severity": None,
                    "seed": seed,
                    "provenance": protocol,
                    "base_target_metrics": base_metrics,
                    "tda_metrics": tda.metrics,
                }
                write_receipt(root, dataset_name, order, seed, "tda", tda_receipt, tda.decisions)
                gated = evaluate_gated_stream(
                    features=features,
                    base_probabilities=probabilities,
                    targets=targets,
                    text_features=text_features_numpy,
                    logit_scale=float(clip.logit_scale.item()),
                    calibrated=calibrated,
                    ema_rate=adaptation["ema_rate"],
                    anchor_cosine_floor=adaptation["anchor_cosine_floor"],
                    max_updates_per_class=adaptation["max_updates_per_class"],
                    visual_residual_scale=adaptation["visual_residual_scale"],
                    max_logit_delta=adaptation["max_logit_delta"],
                    agreements=agreements,
                    ood_scores=embedding_ood_scores(features, text_features_numpy),
                    enable_updates=True,
                )
                gated_receipt = {
                    "dataset": dataset_name,
                    "ablation": "gated",
                    "stream_order": order,
                    "corruption": "none",
                    "severity": None,
                    "seed": seed,
                    "provenance": protocol,
                    "source_metrics": source_result["metrics"],
                    "base_target_metrics": base_metrics,
                    "gated_target_metrics": gated["metrics"],
                    "thresholds": {
                        "shift_median": float(np.median(calibrated.class_shift_thresholds)),
                        "shift_min": float(np.min(calibrated.class_shift_thresholds)),
                        "shift_max": float(np.max(calibrated.class_shift_thresholds)),
                        "confidence": calibrated.confidence_threshold,
                        "agreement": calibrated.agreement_threshold,
                        "ood": calibrated.ood_threshold,
                        "ood_dev_auroc": calibrated.ood_dev_auroc,
                    },
                }
                write_receipt(root, dataset_name, order, seed, "gated", gated_receipt, gated["decisions"])
                for method, metrics in (("tda", tda.metrics), ("gated", gated["metrics"])):
                    records.append(
                        {
                            "dataset": dataset_name,
                            "stream_order": order,
                            "seed": seed,
                            "method": method,
                            "accuracy": metrics.get("accuracy"),
                            "macro_f1": metrics.get("macro_f1"),
                            "ece": metrics.get("ece"),
                            "brier": metrics.get("brier"),
                            "prediction_change_rate": metrics.get("prediction_change_rate"),
                            "adaptation_rate": metrics.get("adaptation_rate"),
                            "update_rate": metrics.get("update_rate"),
                            "final_prototype_drift": metrics.get("final_prototype_drift"),
                            "positive_cache_size": metrics.get("positive_cache_size"),
                            "negative_cache_size": metrics.get("negative_cache_size"),
                            "base_accuracy": base_metrics["accuracy"],
                        }
                    )
                print(f"  completed {dataset_name} {order} seed={seed}", flush=True)
    output = root / "results" / "comparison_matrix" / (
        "_".join(str(seed) for seed in seeds) + "_" + "_".join(orders)
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    fieldnames = list(records[0]) if records else []
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} receipts to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

