"""Encode one seed-invariant evaluation pool in an isolated process."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rctta.config import load_config
from rctta.datasets import load_dataset
from rctta.evaluate import evaluate_zero_shot
from rctta.model import FrozenCLIP
from scripts.run_stress_matrix import _encode_pool_in_chunks, prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pool", choices=("source", "clean", "ood"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--split-seed", type=int, required=True)
    parser.add_argument("--manifest-dir", type=Path, default=Path("configs/splits"))
    parser.add_argument("--class-names", nargs="+")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = load_config(config_path)
    manifest_dir = args.manifest_dir if args.manifest_dir.is_absolute() else root / args.manifest_dir
    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir=root / ".cache" / "open_clip",
    )
    if args.pool == "source":
        source_dataset, source_indices, _, _, _, class_names = prepare_dataset(
            args.dataset, clip, config, args.split_seed, manifest_dir
        )
        result = evaluate_zero_shot(
            clip, source_dataset, source_indices, class_names, compute_agreement=True
        )
    elif args.pool == "clean":
        _, _, target_dataset, target_indices, _, class_names = prepare_dataset(
            args.dataset, clip, config, args.split_seed, manifest_dir
        )
        result = evaluate_zero_shot(
            clip, target_dataset, target_indices, class_names, compute_agreement=True
        )
    else:
        if not args.class_names:
            raise ValueError("OOD encoding requires the target class names")
        class_names = args.class_names
        ood_name = "eurosat" if args.dataset == "oxford_iiit_pet" else "oxford_iiit_pet"
        ood_split = "test" if ood_name == "oxford_iiit_pet" else None
        ood_info = load_dataset(
            ood_name, config["project"]["data_root"], clip.preprocess, ood_split, download=False
        )
        start = max(0, int(args.start))
        stop = len(ood_info.labels) if args.stop is None else min(int(args.stop), len(ood_info.labels))
        result = _encode_pool_in_chunks(
            clip,
            ood_info.dataset,
            np.arange(start, stop, dtype=np.int64),
            clip.encode_text(class_names),
        )
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        probabilities=result["probabilities"],
        features=result["features"],
        targets=result["targets"],
        agreements=result["agreements"],
    )
    print(f"encoded {args.dataset} {args.pool} {len(result['targets'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
