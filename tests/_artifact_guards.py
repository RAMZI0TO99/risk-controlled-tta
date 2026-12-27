from __future__ import annotations

from pathlib import Path


def _directory_contains_files(path: Path) -> bool:
    return path.is_dir() and any(item.is_file() for item in path.rglob("*"))


def v04_source_artifacts_materialized(root: Path) -> bool:
    """Return whether all local datasets needed for source replay are present."""

    return all(
        (
            (root / "data/raw/cifar100/cifar-100-python.tar.gz").is_file(),
            _directory_contains_files(root / "data/raw/eurosat/eurosat/2750"),
            _directory_contains_files(root / "data/raw/oxford_iiit_pet/oxford-iiit-pet/images"),
            (root / "data/raw/oxford_iiit_pet/oxford-iiit-pet/annotations/trainval.txt").is_file(),
            (root / "data/raw/cifar10/cifar-10-batches-py/test_batch").is_file(),
        )
    )
