"""Deterministic, class-aware index splits."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def stratified_indices(
    labels: list[int] | np.ndarray,
    *,
    calibration_fraction: float,
    target_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return calibration, target, and unused indices without overlap."""

    if calibration_fraction < 0 or target_fraction <= 0 or calibration_fraction + target_fraction > 1:
        raise ValueError("fractions must satisfy calibration >= 0, target > 0, and sum <= 1")
    labels_array = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    groups: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels_array):
        groups[int(label)].append(index)
    calibration: list[int] = []
    target: list[int] = []
    unused: list[int] = []
    for label in sorted(groups):
        indices = np.asarray(groups[label], dtype=np.int64)
        rng.shuffle(indices)
        calibration_count = round(len(indices) * calibration_fraction)
        target_count = round(len(indices) * target_fraction)
        calibration.extend(indices[:calibration_count].tolist())
        target.extend(indices[calibration_count : calibration_count + target_count].tolist())
        unused.extend(indices[calibration_count + target_count :].tolist())
    return (
        np.asarray(sorted(calibration), dtype=np.int64),
        np.asarray(sorted(target), dtype=np.int64),
        np.asarray(sorted(unused), dtype=np.int64),
    )

