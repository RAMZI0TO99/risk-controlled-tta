"""Build the deterministic CIFAR-100 split used by the v0.4 development cycle."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torchvision import datasets

from rctta.prompts import resolve_prompt_names
from rctta.splits import get_or_create_stratified_split


def build_split_from_labels(
    labels: list[int] | np.ndarray,
    output: str | Path,
    *,
    split_seed: int = 17,
    calibration_fraction: float = 0.15,
    target_fraction: float = 0.35,
) -> str:
    """Create or validate one locked class-aware split manifest."""

    _, _, _, manifest_hash = get_or_create_stratified_split(
        output,
        dataset="cifar100",
        labels=labels,
        calibration_fraction=calibration_fraction,
        target_fraction=target_fraction,
        split_seed=split_seed,
    )
    return manifest_hash


def build_cifar100_split(
    data_root: str | Path,
    output: str | Path,
    *,
    split_seed: int = 17,
    calibration_fraction: float = 0.15,
    target_fraction: float = 0.35,
    download: bool = False,
) -> str:
    """Load the verified CIFAR-100 test pool and persist its locked split."""

    root = Path(data_root)
    dataset = datasets.CIFAR100(
        root=root / "cifar100",
        train=False,
        transform=None,
        download=download,
    )
    source_names = [str(name) for name in dataset.classes]
    prompt_names = resolve_prompt_names("cifar100", source_names)
    if prompt_names is None:
        raise ValueError("CIFAR-100 prompt mapping is missing or out of order")
    return build_split_from_labels(
        dataset.targets,
        output,
        split_seed=split_seed,
        calibration_fraction=calibration_fraction,
        target_fraction=target_fraction,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("configs/splits/cifar100_split.json")
    )
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--calibration-fraction", type=float, default=0.15)
    parser.add_argument("--target-fraction", type=float, default=0.35)
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_hash = build_cifar100_split(
        args.data_root,
        args.output,
        split_seed=args.split_seed,
        calibration_fraction=args.calibration_fraction,
        target_fraction=args.target_fraction,
        download=args.download,
    )
    print(f"wrote {args.output} manifest_sha256={manifest_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
