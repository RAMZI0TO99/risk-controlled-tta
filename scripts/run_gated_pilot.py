"""Run source-calibrated anchor-constrained adaptation on a target stream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rctta.config import load_config
from rctta.corruptions import CORRUPTIONS
from rctta.datasets import CorruptedDataset, load_dataset
from rctta.evaluate import encode_probabilities, evaluate_zero_shot
from rctta.metrics import classification_metrics
from rctta.model import FrozenCLIP
from rctta.splits import stratified_indices
from rctta.stream_eval import calibrate_gate, embedding_ood_scores, evaluate_gated_stream
from rctta.streams import make_stream_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--dataset", required=True, choices=["oxford_iiit_pet", "eurosat"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--anchor-cosine-floor", type=float, default=None)
    parser.add_argument("--ema-rate", type=float, default=None)
    parser.add_argument("--stream-order", choices=["random", "class_blocks", "dirichlet"], default="class_blocks")
    parser.add_argument("--corruption", choices=["none", *CORRUPTIONS], default="none")
    parser.add_argument("--severity", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--ablation", choices=["gated", "no_update", "unconstrained"], default="gated")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    seed = config["project"]["seed"] if args.seed is None else args.seed
    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir="D:/Aenv/pro 4/.cache/open_clip",
    )
    if args.dataset == "oxford_iiit_pet":
        source_info = load_dataset(args.dataset, config["project"]["data_root"], clip.preprocess, "trainval")
        target_info = load_dataset(args.dataset, config["project"]["data_root"], clip.preprocess, "test")
        source_indices = np.arange(len(source_info.labels), dtype=np.int64)
        target_indices = np.arange(len(target_info.labels), dtype=np.int64)
        source_dataset, target_dataset = source_info.dataset, target_info.dataset
        target_labels = target_info.labels
        class_names = source_info.class_names
        if args.corruption != "none":
            raw_target = load_dataset(args.dataset, config["project"]["data_root"], None, "test")
            target_dataset = CorruptedDataset(
                raw_target.dataset,
                clip.preprocess,
                args.corruption,
                args.severity,
                seed,
            )
    else:
        info = load_dataset(args.dataset, config["project"]["data_root"], clip.preprocess)
        source_indices, target_indices, _ = stratified_indices(
            info.labels,
            calibration_fraction=config["datasets"]["calibration_fraction"],
            target_fraction=config["datasets"]["target_fraction"],
            seed=seed,
        )
        source_dataset = target_dataset = info.dataset
        target_labels = info.labels
        class_names = info.class_names
        if args.corruption != "none":
            raw_info = load_dataset(args.dataset, config["project"]["data_root"], None)
            target_dataset = CorruptedDataset(
                raw_info.dataset,
                clip.preprocess,
                args.corruption,
                args.severity,
                seed,
            )

    adaptation = config["adaptation"]
    use_agreement = bool(adaptation["use_augmentation_agreement"])
    source_result = evaluate_zero_shot(
        clip, source_dataset, source_indices, class_names, compute_agreement=use_agreement
    )
    stream_order = make_stream_indices(
        np.asarray([target_labels[index] for index in target_indices], dtype=np.int64),
        order=args.stream_order,
        seed=seed,
        dirichlet_alpha=config["stream"]["dirichlet_alpha"],
    )
    target_indices = target_indices[stream_order]
    if args.limit is not None:
        target_indices = target_indices[: args.limit]
    target_result = evaluate_zero_shot(
        clip, target_dataset, target_indices, class_names, compute_agreement=use_agreement
    )
    if args.limit is not None:
        for key in ("probabilities", "targets", "features", "agreements"):
            if key in target_result:
                target_result[key] = target_result[key][: args.limit]
        target_result["metrics"] = classification_metrics(
            target_result["probabilities"], target_result["targets"]
        )

    text_features = clip.encode_text(class_names)
    ood_encoded = None
    if adaptation["use_ood_gate"]:
        ood_name = "eurosat" if args.dataset == "oxford_iiit_pet" else "oxford_iiit_pet"
        ood_split = "test" if ood_name == "oxford_iiit_pet" else None
        ood_info = load_dataset(ood_name, config["project"]["data_root"], clip.preprocess, ood_split)
        ood_count = min(256, len(ood_info.labels))
        ood_encoded = encode_probabilities(
            clip,
            ood_info.dataset,
            np.arange(ood_count, dtype=np.int64),
            text_features,
        )

    calibrated = calibrate_gate(
        source_result["features"],
        source_result["probabilities"],
        source_result["targets"],
        shift_quantile=adaptation["shift_quantile"],
        confidence_quantile=adaptation["confidence_quantile"],
        agreement_threshold=adaptation["agreement_threshold"],
        ood_quantile=adaptation["ood_quantile"],
        min_pseudolabel_precision=adaptation["min_pseudolabel_precision"],
        known_ood_scores=embedding_ood_scores(source_result["features"], text_features.cpu().numpy()),
        unknown_ood_scores=(
            embedding_ood_scores(ood_encoded["features"], text_features.cpu().numpy())
            if ood_encoded is not None
            else None
        ),
    )
    text_features = text_features.cpu().numpy()
    if args.ablation == "unconstrained":
        anchor_cosine_floor = -1.0
        require_prediction_consistency = False
    else:
        anchor_cosine_floor = (
            adaptation["anchor_cosine_floor"]
            if args.anchor_cosine_floor is None
            else args.anchor_cosine_floor
        )
        require_prediction_consistency = adaptation["require_prediction_consistency"]
    enable_updates = args.ablation != "no_update"
    gated = evaluate_gated_stream(
        features=target_result["features"],
        base_probabilities=target_result["probabilities"],
        targets=target_result["targets"],
        text_features=text_features,
        logit_scale=float(clip.logit_scale.item()),
        calibrated=calibrated,
        ema_rate=adaptation["ema_rate"] if args.ema_rate is None else args.ema_rate,
        anchor_cosine_floor=anchor_cosine_floor,
        max_updates_per_class=adaptation["max_updates_per_class"],
        agreements=target_result.get("agreements"),
        ood_scores=embedding_ood_scores(target_result["features"], text_features),
        require_prediction_consistency=require_prediction_consistency,
        enable_updates=enable_updates,
    )
    stream_name = args.stream_order
    shift_name = "clean" if args.corruption == "none" else f"{args.corruption}_s{args.severity}"
    run_name = f"{args.ablation}_{stream_name}_{shift_name}_seed{seed}"
    output = Path(config["project"]["output_root"]) / "gated" / args.dataset / run_name
    output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "dataset": args.dataset,
        "ablation": args.ablation,
        "stream_order": args.stream_order,
        "corruption": args.corruption,
        "severity": args.severity if args.corruption != "none" else None,
        "seed": seed,
        "source_metrics": source_result["metrics"],
        "base_target_metrics": target_result["metrics"],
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
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (output / "decisions.json").write_text(json.dumps(gated["decisions"], indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

