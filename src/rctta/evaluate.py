"""Frozen zero-shot evaluation and reproducibility receipts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .metrics import classification_metrics
from .model import FrozenCLIP


def encode_probabilities(
    clip: FrozenCLIP,
    dataset: Any,
    indices: np.ndarray,
    text_features: torch.Tensor,
    *,
    batch_size: int = 16,
    num_workers: int = 0,
    compute_agreement: bool = False,
) -> dict[str, np.ndarray]:
    """Encode arbitrary images against a supplied class vocabulary."""

    subset = Subset(dataset, indices.tolist())
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=clip.device.type == "cuda",
    )
    all_probabilities: list[np.ndarray] = []
    all_features: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_agreements: list[np.ndarray] = []
    for images, targets in loader:
        image_features = clip.encode_images(images)
        logits = clip.logits(image_features, text_features)
        all_probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
        all_features.append(image_features.cpu().numpy())
        all_targets.append(targets.numpy())
        if compute_agreement:
            augmented_features = clip.encode_images(images.flip(dims=(-1,)))
            augmented_logits = clip.logits(augmented_features, text_features)
            all_agreements.append(
                (logits.argmax(dim=-1).cpu() == augmented_logits.argmax(dim=-1).cpu())
                .numpy()
                .astype(np.float32)
            )
    result = {
        "probabilities": np.concatenate(all_probabilities, axis=0),
        "features": np.concatenate(all_features, axis=0),
        "targets": np.concatenate(all_targets, axis=0),
    }
    if compute_agreement:
        result["agreements"] = np.concatenate(all_agreements, axis=0)
    return result


def evaluate_zero_shot(
    clip: FrozenCLIP,
    dataset: Any,
    indices: np.ndarray,
    class_names: list[str],
    *,
    batch_size: int = 16,
    num_workers: int = 0,
    compute_agreement: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    if clip.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(clip.device)
    text_features = clip.encode_text(class_names)
    encoded = encode_probabilities(
        clip,
        dataset,
        indices,
        text_features,
        batch_size=batch_size,
        num_workers=num_workers,
        compute_agreement=compute_agreement,
    )
    elapsed = time.perf_counter() - start
    probabilities = encoded["probabilities"]
    targets = encoded["targets"]
    features = encoded["features"]
    metrics = classification_metrics(probabilities, targets)
    metrics.update(
        {
            "samples": len(targets),
            "elapsed_seconds": float(elapsed),
            "images_per_second": float(len(targets) / elapsed) if elapsed else 0.0,
            "peak_gpu_memory_mb": float(
                torch.cuda.max_memory_allocated(clip.device) / (1024**2)
                if clip.device.type == "cuda"
                else 0.0
            ),
        }
    )
    result = {"metrics": metrics, "probabilities": probabilities, "targets": targets, "features": features}
    if compute_agreement:
        result["agreements"] = encoded["agreements"]
    return result


def write_result(path: str | Path, result: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "probabilities": result["probabilities"],
        "targets": result["targets"],
        "features": result.get("features"),
    }
    if result.get("agreements") is not None:
        arrays["agreements"] = result["agreements"]
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    output.with_suffix(".json").write_text(json.dumps(result["metrics"], indent=2) + "\n", encoding="utf-8")

