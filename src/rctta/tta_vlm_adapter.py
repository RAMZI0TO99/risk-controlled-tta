"""Local adapter for the TTA-VLM online TDA baseline.

The equations follow ``external/tta-vlm/online_method/tda.py``. The adapter
keeps tensors on the caller's device and removes the reference code's hard-
coded CUDA calls so it can run inside our evaluation harness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .metrics import classification_metrics

TDA_PARAMS = {
    "oxford_iiit_pet": (2.0, 7.0),
    "eurosat": (4.0, 8.0),
}


@dataclass
class TDAResult:
    metrics: dict[str, float]
    probabilities: np.ndarray
    decisions: list[dict[str, float | int]]


class TDAAdapter:
    """Faithful online positive/negative cache adaptation from TTA-VLM."""

    def __init__(
        self,
        dataset_name: str,
        num_classes: int,
        *,
        positive_capacity: int = 3,
        negative_capacity: int = 2,
        negative_alpha: float = 0.117,
        negative_beta: float = 1.0,
    ) -> None:
        if dataset_name not in TDA_PARAMS:
            raise ValueError(f"No TTA-VLM TDA parameters for {dataset_name}")
        self.pos_alpha, self.pos_beta = TDA_PARAMS[dataset_name]
        self.neg_alpha = negative_alpha
        self.neg_beta = negative_beta
        self.num_classes = num_classes
        self.positive_capacity = positive_capacity
        self.negative_capacity = negative_capacity
        self.positive_cache: dict[int, list[tuple[torch.Tensor, float]]] = {}
        self.negative_cache: dict[int, list[tuple[torch.Tensor, float, torch.Tensor]]] = {}

    @staticmethod
    def _entropy(probabilities: torch.Tensor) -> float:
        return float(-(probabilities * torch.log(probabilities + 1e-5)).sum())

    @staticmethod
    def _update_positive(
        cache: dict[int, list[tuple[torch.Tensor, float]]],
        prediction: int,
        feature: torch.Tensor,
        entropy: float,
        capacity: int,
    ) -> None:
        item = (feature.detach().clone(), entropy)
        entries = cache.setdefault(prediction, [])
        if len(entries) < capacity:
            entries.append(item)
        elif entropy < entries[-1][1]:
            entries[-1] = item
        entries.sort(key=lambda value: value[1])

    @staticmethod
    def _update_negative(
        cache: dict[int, list[tuple[torch.Tensor, float, torch.Tensor]]],
        prediction: int,
        feature: torch.Tensor,
        entropy: float,
        probabilities: torch.Tensor,
        capacity: int,
    ) -> None:
        item = (feature.detach().clone(), entropy, probabilities.detach().clone())
        entries = cache.setdefault(prediction, [])
        if len(entries) < capacity:
            entries.append(item)
        elif entropy < entries[-1][1]:
            entries[-1] = item
        entries.sort(key=lambda value: value[1])

    @staticmethod
    def _cache_logits(
        feature: torch.Tensor,
        cache: dict[int, list[tuple]],
        alpha: float,
        beta: float,
        num_classes: int,
        *,
        negative: bool,
    ) -> torch.Tensor:
        if not cache:
            return torch.zeros((1, num_classes), dtype=feature.dtype, device=feature.device)
        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        for class_index in sorted(cache):
            for item in cache[class_index]:
                keys.append(item[0])
                if negative:
                    values.append(item[2])
                else:
                    one_hot = torch.zeros(num_classes, dtype=feature.dtype, device=feature.device)
                    one_hot[class_index] = 1.0
                    values.append(one_hot.unsqueeze(0))
        cache_keys = torch.cat(keys, dim=0).to(feature.device).T
        if negative:
            cache_values = torch.cat(values, dim=0).to(feature.device)
            cache_values = ((cache_values > 0.03) & (cache_values < 1.0)).to(feature.dtype)
        else:
            cache_values = torch.cat(values, dim=0).to(feature.device)
        affinity = feature @ cache_keys
        weights = (-(beta - beta * affinity)).exp()
        return alpha * (weights @ cache_values)

    def process(
        self,
        feature: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: float,
    ) -> tuple[torch.Tensor, dict[str, float | int]]:
        feature = feature.detach().float().reshape(1, -1)
        text_features = text_features.detach().float()
        logits = logit_scale * feature @ text_features.T
        probabilities = logits.softmax(dim=-1)
        entropy = self._entropy(probabilities.squeeze(0))
        prediction = int(logits.argmax(dim=1).item())
        self._update_positive(
            self.positive_cache,
            prediction,
            feature,
            entropy,
            self.positive_capacity,
        )
        normalized_entropy = entropy / math.log2(self.num_classes)
        if 0.2 < normalized_entropy < 0.5:
            self._update_negative(
                self.negative_cache,
                prediction,
                feature,
                entropy,
                probabilities,
                self.negative_capacity,
            )
        output = logits.clone()
        output += self._cache_logits(
            feature,
            self.positive_cache,
            self.pos_alpha,
            self.pos_beta,
            self.num_classes,
            negative=False,
        )
        output -= self._cache_logits(
            feature,
            self.negative_cache,
            self.neg_alpha,
            self.neg_beta,
            self.num_classes,
            negative=True,
        )
        adapted_probabilities = output.softmax(dim=-1)
        decision = {
            "base_prediction": prediction,
            "adapted_prediction": int(output.argmax(dim=1).item()),
            "entropy": entropy,
            "normalized_entropy": normalized_entropy,
            "positive_cache_size": sum(len(items) for items in self.positive_cache.values()),
            "negative_cache_size": sum(len(items) for items in self.negative_cache.values()),
        }
        return adapted_probabilities, decision


def evaluate_tda_stream(
    *,
    dataset_name: str,
    features: np.ndarray,
    targets: np.ndarray,
    text_features: np.ndarray,
    logit_scale: float,
    metric_mask: np.ndarray | None = None,
) -> TDAResult:
    adapter = TDAAdapter(dataset_name, text_features.shape[0])
    text = torch.from_numpy(text_features).float()
    probabilities: list[np.ndarray] = []
    decisions: list[dict[str, float | int]] = []
    for feature in features:
        adapted, decision = adapter.process(torch.from_numpy(feature), text, logit_scale)
        probabilities.append(adapted.squeeze(0).numpy())
        decisions.append(decision)
    probability_array = np.asarray(probabilities, dtype=np.float32)
    metric_mask = np.ones(len(targets), dtype=bool) if metric_mask is None else metric_mask
    metrics = classification_metrics(probability_array[metric_mask], targets[metric_mask])
    metrics.update(
        {
            "samples": int(metric_mask.sum()),
            "positive_cache_size": float(decisions[-1]["positive_cache_size"]) if decisions else 0.0,
            "negative_cache_size": float(decisions[-1]["negative_cache_size"]) if decisions else 0.0,
            "prediction_change_rate": float(
                np.mean(
                    [
                        item["base_prediction"] != item["adapted_prediction"]
                        for item in decisions
                    ]
                )
            )
            if decisions
            else 0.0,
        }
    )
    return TDAResult(metrics=metrics, probabilities=probability_array, decisions=decisions)

