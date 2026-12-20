"""Small torchvision dataset adapters with stable class-name access."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets

from .corruptions import apply_corruption


@dataclass
class DatasetInfo:
    dataset: Any
    class_names: list[str]
    labels: list[int]


EUROSAT_CLASS_NAMES = (
    "Annual Crop Land",
    "Forest",
    "Herbaceous Vegetation Land",
    "Highway or Road",
    "Industrial Buildings",
    "Pasture Land",
    "Permanent Crop Land",
    "Residential Buildings",
    "River",
    "Sea or Lake",
)


def canonical_class_names(dataset_name: str, class_names: list[str]) -> list[str]:
    """Return stable natural-language names for text prompting."""

    if dataset_name.lower() == "eurosat" and len(class_names) == len(EUROSAT_CLASS_NAMES):
        return list(EUROSAT_CLASS_NAMES)
    return [" ".join(name.replace("_", " ").split()) for name in class_names]


class CorruptedDataset(Dataset):
    """Apply a deterministic corruption before the model preprocessing step."""

    def __init__(self, base: Dataset, preprocess: Any, name: str, severity: int, seed: int) -> None:
        self.base = base
        self.preprocess = preprocess
        self.name = name
        self.severity = severity
        self.seed = seed

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image, label = self.base[index]
        corruption_id = int.from_bytes(
            hashlib.sha256(self.name.encode("utf-8")).digest()[:4], "little"
        )
        sample_seed = int(
            np.random.SeedSequence([self.seed, self.severity, corruption_id, index]).generate_state(1)[0]
        )
        corrupted = apply_corruption(image, self.name, self.severity, sample_seed)
        return self.preprocess(corrupted), int(label)


def load_dataset(
    name: str,
    root: str | Path,
    transform: Any,
    split: str | None = None,
    *,
    download: bool = True,
) -> DatasetInfo:
    root = Path(root)
    normalized = name.lower()
    if normalized == "caltech101":
        dataset = datasets.Caltech101(root=root / "caltech101", transform=transform, download=download)
        class_names = canonical_class_names(normalized, list(dataset.categories))
        labels = [int(label) for label in dataset.y]
    elif normalized == "oxford_iiit_pet":
        dataset = datasets.OxfordIIITPet(
            root=root / "oxford_iiit_pet",
            split=split or "trainval",
            transform=transform,
            download=download,
        )
        class_names = canonical_class_names(normalized, [str(name) for name in dataset.classes])
        labels = [int(label) for label in dataset._labels]
    elif normalized == "eurosat":
        dataset = datasets.EuroSAT(root=root / "eurosat", transform=transform, download=download)
        class_names = canonical_class_names(normalized, [str(name) for name in dataset.classes])
        labels = [int(label) for _, label in dataset.samples]
    elif normalized == "cifar10":
        dataset = datasets.CIFAR10(
            root=root / "cifar10", train=False, transform=transform, download=download
        )
        class_names = canonical_class_names(normalized, [str(name) for name in dataset.classes])
        labels = [int(label) for _, label in dataset]
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    return DatasetInfo(dataset=dataset, class_names=class_names, labels=labels)

