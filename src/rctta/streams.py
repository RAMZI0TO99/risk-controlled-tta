"""Deterministic IID and non-IID stream orders with explicit OOD handling."""

from __future__ import annotations

import numpy as np


def _class_blocks(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a shuffled permutation made of one block per known class."""

    class_ids = np.unique(labels)
    groups = {class_id: np.flatnonzero(labels == class_id) for class_id in class_ids}
    for indices in groups.values():
        rng.shuffle(indices)
    class_order = rng.permutation(class_ids)
    return (
        np.concatenate([groups[class_id] for class_id in class_order])
        if len(class_ids)
        else np.array([], dtype=np.int64)
    )


def _dirichlet_slots(
    labels: np.ndarray,
    rng: np.random.Generator,
    alpha: float,
    num_slots: int,
) -> np.ndarray:
    """Allocate each class across temporal slots sampled from a Dirichlet law."""

    if alpha <= 0.0:
        raise ValueError("dirichlet_alpha must be positive")
    if num_slots < 2:
        raise ValueError("dirichlet_num_slots must be at least 2")
    class_ids = np.unique(labels)
    if len(class_ids) == 0:
        return np.array([], dtype=np.int64)
    slot_groups: list[list[int]] = [[] for _ in range(num_slots)]
    for class_id in class_ids:
        indices = np.flatnonzero(labels == class_id).copy()
        rng.shuffle(indices)
        proportions = rng.dirichlet(np.full(num_slots, alpha, dtype=np.float64))
        counts = rng.multinomial(len(indices), proportions)
        start = 0
        for slot, count in enumerate(counts):
            slot_groups[slot].extend(indices[start : start + count].tolist())
            start += count
    ordered: list[np.ndarray] = []
    for group in slot_groups:
        slot = np.asarray(group, dtype=np.int64)
        rng.shuffle(slot)
        ordered.append(slot)
    return np.concatenate(ordered) if ordered else np.array([], dtype=np.int64)


def _interleave_ood(
    known_order: np.ndarray,
    ood_indices: np.ndarray,
    rng: np.random.Generator,
    mode: str,
) -> np.ndarray:
    """Insert OOD indices without treating them as a known class."""

    known_order = np.asarray(known_order, dtype=np.int64)
    ood_indices = np.asarray(ood_indices, dtype=np.int64).copy()
    if len(ood_indices) == 0:
        return known_order
    rng.shuffle(ood_indices)
    if mode == "burst":
        position = int(rng.integers(0, len(known_order) + 1))
        return np.concatenate([known_order[:position], ood_indices, known_order[position:]])
    if mode != "uniform":
        raise ValueError(f"Unknown OOD interleave mode: {mode}")
    total = len(known_order) + len(ood_indices)
    ood_positions = np.sort(rng.choice(total, size=len(ood_indices), replace=False))
    output = np.empty(total, dtype=np.int64)
    output[ood_positions] = ood_indices
    known_positions = np.setdiff1d(
        np.arange(total, dtype=np.int64), ood_positions, assume_unique=True
    )
    output[known_positions] = known_order
    return output


def make_stream_indices(
    labels: np.ndarray,
    order: str,
    seed: int,
    dirichlet_alpha: float = 0.3,
    dirichlet_num_slots: int = 20,
    ood_interleave: str = "uniform",
) -> np.ndarray:
    """Return a deterministic stream permutation.

    Negative labels identify OOD items. They are excluded from class-order
    generation and inserted with the explicit OOD schedule afterward.
    """

    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    all_indices = np.arange(len(labels), dtype=np.int64)
    ood_indices = all_indices[labels < 0]
    known_indices = all_indices[labels >= 0]
    known_labels = labels[known_indices]
    if order == "random":
        return rng.permutation(all_indices)
    if order == "class_blocks":
        known_order_local = _class_blocks(known_labels, rng)
    elif order == "dirichlet":
        known_order_local = _dirichlet_slots(
            known_labels,
            rng,
            alpha=dirichlet_alpha,
            num_slots=dirichlet_num_slots,
        )
    else:
        raise ValueError(f"Unknown stream order: {order}")
    known_order = known_indices[known_order_local]
    return _interleave_ood(known_order, ood_indices, rng, ood_interleave)
