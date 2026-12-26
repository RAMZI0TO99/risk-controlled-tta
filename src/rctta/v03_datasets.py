"""v0.3 dataset adapters with locked prompt-name resolution.

This module is intentionally separate from the frozen v0.2 dataset adapter.
The v0.3 protocol can add sources without changing the code covered by the
published v0.2 receipt locks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torchvision import datasets

from .datasets import DatasetInfo
from .prompts import resolve_prompt_names


def _dataset_root(root: str | Path, name: str) -> Path:
    return Path(root) / name


def _resolve_names(name: str, source_names: list[str]) -> list[str]:
    prompt_names = resolve_prompt_names(name, source_names)
    if prompt_names is None:
        raise ValueError(f"No locked prompt mapping is available for {name}")
    return prompt_names


def load_v03_dataset(
    name: str,
    root: str | Path,
    transform: Any,
    split: str | None = None,
    *,
    download: bool = False,
) -> DatasetInfo:
    """Load one v0.3 dataset and enforce its locked source-label order."""

    normalized = name.lower()
    root_path = Path(root)
    if normalized == "oxford_iiit_pet":
        dataset = datasets.OxfordIIITPet(
            root=_dataset_root(root_path, normalized),
            split=split or "trainval",
            transform=transform,
            download=download,
        )
        source_names = [str(value) for value in dataset.classes]
        labels = [int(value) for value in dataset._labels]
    elif normalized == "eurosat":
        dataset = datasets.EuroSAT(
            root=_dataset_root(root_path, normalized),
            transform=transform,
            download=download,
        )
        source_names = [str(value) for value in dataset.classes]
        labels = [int(value) for _, value in dataset.samples]
    elif normalized == "cifar10":
        dataset = datasets.CIFAR10(
            root=_dataset_root(root_path, normalized),
            train=False,
            transform=transform,
            download=download,
        )
        source_names = [str(value) for value in dataset.classes]
        labels = [int(value) for value in dataset.targets]
    elif normalized == "cifar100":
        dataset = datasets.CIFAR100(
            root=_dataset_root(root_path, normalized),
            train=False,
            transform=transform,
            download=download,
        )
        source_names = [str(value) for value in dataset.classes]
        labels = [int(value) for value in dataset.targets]
    else:
        raise ValueError(f"Unsupported v0.3 dataset: {name}")
    return DatasetInfo(
        dataset=dataset,
        class_names=_resolve_names(normalized, source_names),
        labels=labels,
    )
