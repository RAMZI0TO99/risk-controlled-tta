"""Deterministic stream orders for IID and non-IID pilot experiments."""

from __future__ import annotations

import numpy as np


def make_stream_indices(
    labels: np.ndarray,
    order: str,
    seed: int,
    dirichlet_alpha: float = 0.3,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if order == "random":
        return rng.permutation(len(labels))
    class_ids = np.unique(labels)
    groups = {class_id: np.flatnonzero(labels == class_id) for class_id in class_ids}
    for indices in groups.values():
        rng.shuffle(indices)
    if order == "class_blocks":
        class_order = rng.permutation(class_ids)
    elif order == "dirichlet":
        weights = rng.dirichlet(np.full(len(class_ids), dirichlet_alpha))
        class_order = class_ids[np.argsort(-weights)]
    else:
        raise ValueError(f"Unknown stream order: {order}")
    return np.concatenate([groups[class_id] for class_id in class_order])

