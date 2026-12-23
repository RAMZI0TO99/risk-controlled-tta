"""Run the local adapter for the TTA-VLM online TDA baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rctta.config import load_config
from rctta.corruptions import CORRUPTIONS
from rctta.datasets import CorruptedDataset, load_dataset
from rctta.evaluate import evaluate_zero_shot
from rctta.model import FrozenCLIP
from rctta.splits import stratified_indices
from rctta.streams import make_stream_indices
from rctta.tta_vlm_adapter import evaluate_tda_stream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--dataset", required=True, choices=["oxford_iiit_pet", "eurosat"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stream-order", choices=["random", "class_blocks", "dirichlet"], default="class_blocks")
    parser.add_argument("--corruption", choices=["none", *CORRUPTIONS], default="none")
    parser.add_argument("--severity", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    seed = config["project"]["seed"] if args.seed is None else args.seed
    root = Path(__file__).parents[1]
    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir=root / ".cache" / "open_clip",
    )
    if args.dataset == "oxford_iiit_pet":
        source_info = load_dataset(args.dataset, config["project"]["data_root"], clip.preprocess, "trainval")
        target_info = load_dataset(args.dataset, config["project"]["data_root"], clip.preprocess, "test")
        target_indices = np.arange(len(target_info.labels), dtype=np.int64)
        target_labels = target_info.labels
        class_names = source_info.class_names
        target_dataset = target_info.dataset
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
        _, target_indices, _ = stratified_indices(
            info.labels,
            calibration_fraction=config["datasets"]["calibration_fraction"],
            target_fraction=config["datasets"]["target_fraction"],
            seed=seed,
        )
        target_labels = info.labels
        class_names = info.class_names
        target_dataset = info.dataset
        if args.corruption != "none":
            raw_info = load_dataset(args.dataset, config["project"]["data_root"], None)
            target_dataset = CorruptedDataset(
                raw_info.dataset,
                clip.preprocess,
                args.corruption,
                args.severity,
                seed,
            )
    order = make_stream_indices(
        np.asarray([target_labels[index] for index in target_indices], dtype=np.int64),
        order=args.stream_order,
        seed=seed,
        dirichlet_alpha=config["stream"]["dirichlet_alpha"],
    )
    target_indices = target_indices[order]
    if args.limit is not None:
        target_indices = target_indices[: args.limit]
    target_result = evaluate_zero_shot(clip, target_dataset, target_indices, class_names)
    text_features = clip.encode_text(class_names).cpu().numpy()
    tda = evaluate_tda_stream(
        dataset_name=args.dataset,
        features=target_result["features"],
        targets=target_result["targets"],
        text_features=text_features,
        logit_scale=float(clip.logit_scale.item()),
    )
    shift_name = "clean" if args.corruption == "none" else f"{args.corruption}_s{args.severity}"
    run_name = f"tda_{args.stream_order}_{shift_name}_seed{seed}"
    output = Path(config["project"]["output_root"]) / "tta_vlm" / args.dataset / run_name
    output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "dataset": args.dataset,
        "baseline": "TTA-VLM-TDA",
        "stream_order": args.stream_order,
        "corruption": args.corruption,
        "severity": args.severity if args.corruption != "none" else None,
        "seed": seed,
        "base_target_metrics": target_result["metrics"],
        "tda_metrics": tda.metrics,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (output / "decisions.json").write_text(json.dumps(tda.decisions, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

