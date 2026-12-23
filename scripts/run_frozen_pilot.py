"""Run the first frozen zero-shot pilot on one local dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rctta.config import load_config
from rctta.corruptions import CORRUPTIONS
from rctta.datasets import CorruptedDataset, load_dataset
from rctta.evaluate import evaluate_zero_shot, write_result
from rctta.model import FrozenCLIP
from rctta.splits import stratified_indices
from rctta.streams import make_stream_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--dataset", required=True, choices=["oxford_iiit_pet", "eurosat"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stream-order", choices=["random", "class_blocks", "dirichlet"], default="random")
    parser.add_argument("--corruption", choices=["none", *CORRUPTIONS], default="none")
    parser.add_argument("--severity", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    seed = config["project"]["seed"] if args.seed is None else args.seed
    root = Path(__file__).parents[1]
    cache_dir = root / ".cache" / "open_clip"
    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir=cache_dir,
    )
    if args.dataset == "oxford_iiit_pet":
        calibration_info = load_dataset(args.dataset, config["project"]["data_root"], clip.preprocess, "trainval")
        target_info = load_dataset(args.dataset, config["project"]["data_root"], clip.preprocess, "test")
        target_indices = np.arange(len(target_info.labels), dtype=np.int64)
        class_names = calibration_info.class_names
        dataset = target_info.dataset
        target_labels = target_info.labels
        if args.corruption != "none":
            raw_target = load_dataset(args.dataset, config["project"]["data_root"], None, "test")
            dataset = CorruptedDataset(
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
        class_names = info.class_names
        dataset = info.dataset
        target_labels = info.labels
        if args.corruption != "none":
            raw_info = load_dataset(args.dataset, config["project"]["data_root"], None)
            dataset = CorruptedDataset(
                raw_info.dataset,
                clip.preprocess,
                args.corruption,
                args.severity,
                seed,
            )
    stream = make_stream_indices(
        np.asarray([target_labels[i] for i in target_indices], dtype=np.int64),
        order=args.stream_order,
        seed=seed,
        dirichlet_alpha=config["stream"]["dirichlet_alpha"],
    )
    target_indices = target_indices[stream]
    if args.limit is not None:
        target_indices = target_indices[: args.limit]
    result = evaluate_zero_shot(clip, dataset, target_indices, class_names)
    run_name = ("clean" if args.corruption == "none" else f"{args.corruption}_s{args.severity}") + f"_seed{seed}"
    output = Path(config["project"]["output_root"]) / "frozen" / args.dataset / run_name
    write_result(output, result)
    print(result["metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

