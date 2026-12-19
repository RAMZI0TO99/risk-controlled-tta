"""Metrics kept independent of the model runner."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score


def expected_calibration_error(probabilities: np.ndarray, targets: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correctness = (predictions == targets).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in pairwise(edges):
        mask = (confidence > lower) & (confidence <= upper)
        if np.any(mask):
            error += mask.mean() * abs(correctness[mask].mean() - confidence[mask].mean())
    return float(error)


def multiclass_brier_score(probabilities: np.ndarray, targets: np.ndarray) -> float:
    one_hot = np.zeros_like(probabilities, dtype=np.float64)
    one_hot[np.arange(len(targets)), targets] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def classification_metrics(probabilities: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "ece": expected_calibration_error(probabilities, targets),
        "brier": multiclass_brier_score(probabilities, targets),
    }


def binary_brier_score(probabilities: np.ndarray, targets: np.ndarray) -> float:
    return float(brier_score_loss(targets, probabilities))

