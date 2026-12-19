"""Run the first frozen zero-shot pilot on one local dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rctta.config import load_config
from rctta.datasets import load_dataset
from rctta.evaluate import evaluate_zero_shot, write_result
from rctta.model import FrozenCLIP
from rctta.splits import stratified_indices
from rctta.streams import make_stream_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--dataset", required=True, choices=["oxford_iiit_pet", "eurosat"])
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    cache_dir = Path("D:/Aenv/pro 4/.cache/open_clip")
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
    else:
        info = load_dataset(args.dataset, config["project"]["data_root"], clip.preprocess)
        _, target_indices, _ = stratified_indices(
            info.labels,
            calibration_fraction=config["datasets"]["calibration_fraction"],
            target_fraction=config["datasets"]["target_fraction"],
            seed=config["project"]["seed"],
        )
        class_names = info.class_names
        dataset = info.dataset
    stream = make_stream_indices(
        np.asarray([target_info.labels[i] for i in target_indices], dtype=np.int64)
        if args.dataset == "oxford_iiit_pet"
        else np.asarray([info.labels[i] for i in target_indices], dtype=np.int64),
        order="random",
        seed=config["stream"]["seed"],
        dirichlet_alpha=config["stream"]["dirichlet_alpha"],
    )
    target_indices = target_indices[stream]
    if args.limit is not None:
        target_indices = target_indices[: args.limit]
    result = evaluate_zero_shot(clip, dataset, target_indices, class_names)
    output = Path(config["project"]["output_root"]) / "frozen" / args.dataset
    write_result(output, result)
    print(result["metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

