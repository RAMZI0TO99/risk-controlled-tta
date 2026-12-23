"""Clean-room PyTorch implementation of the online TDA baseline.

Implements the positive/negative cache test-time adaptation equations from
Training-Free Dynamic Adapter (TDA; Karmanov et al., CVPR 2024) using the
online evaluation parameterization studied in TTA-VLM (Sheng et al.,
NeurIPS 2025). This module is an independent clean-room implementation
written for this harness; the third-party ``external/tta-vlm`` reference
repository is not redistributed with this project.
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
TDA_TELEMETRY_FIELDS = (
    "total_samples",
    "known_samples",
    "ood_samples",
    "positive_inserted_count",
    "positive_inserted_known_count",
    "positive_inserted_ood_count",
    "negative_inserted_count",
    "negative_inserted_known_count",
    "negative_inserted_ood_count",
    "positive_evicted_count",
    "positive_evicted_known_count",
    "positive_evicted_ood_count",
    "negative_evicted_count",
    "negative_evicted_known_count",
    "negative_evicted_ood_count",
    "positive_cache_known_size",
    "positive_cache_ood_size",
    "positive_cache_untracked_size",
    "negative_cache_known_size",
    "negative_cache_ood_size",
    "negative_cache_untracked_size",
    "prediction_change_rate_known",
    "prediction_change_rate_ood",
)


@dataclass
class TDAResult:
    metrics: dict[str, float]
    probabilities: np.ndarray
    decisions: list[dict[str, float | int | bool]]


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
        self.positive_cache: dict[int, list[tuple[torch.Tensor, float, int]]] = {}
        self.negative_cache: dict[int, list[tuple[torch.Tensor, float, torch.Tensor, int]]] = {}

    @staticmethod
    def _entropy(probabilities: torch.Tensor) -> float:
        return float(-(probabilities * torch.log(probabilities + 1e-5)).sum())

    @staticmethod
    def _update_positive(
        cache: dict[int, list[tuple[torch.Tensor, float, int]]],
        prediction: int,
        feature: torch.Tensor,
        entropy: float,
        capacity: int,
        item_id: int,
    ) -> dict[str, bool | int]:
        item = (feature.detach().clone(), entropy, item_id)
        entries = cache.setdefault(prediction, [])
        evicted_id = -1
        if len(entries) < capacity:
            entries.append(item)
        elif entropy < entries[-1][1]:
            evicted_id = int(entries[-1][2])
            entries[-1] = item
        else:
            entries.sort(key=lambda value: value[1])
            return {
                "inserted": False,
                "evicted": False,
                "evicted_id": evicted_id,
            }
        entries.sort(key=lambda value: value[1])
        return {
            "inserted": True,
            "evicted": evicted_id >= 0,
            "evicted_id": evicted_id,
        }

    @staticmethod
    def _update_negative(
        cache: dict[int, list[tuple[torch.Tensor, float, torch.Tensor, int]]],
        prediction: int,
        feature: torch.Tensor,
        entropy: float,
        probabilities: torch.Tensor,
        capacity: int,
        item_id: int,
    ) -> dict[str, bool | int]:
        item = (feature.detach().clone(), entropy, probabilities.detach().clone(), item_id)
        entries = cache.setdefault(prediction, [])
        evicted_id = -1
        if len(entries) < capacity:
            entries.append(item)
        elif entropy < entries[-1][1]:
            evicted_id = int(entries[-1][3])
            entries[-1] = item
        else:
            entries.sort(key=lambda value: value[1])
            return {
                "inserted": False,
                "evicted": False,
                "evicted_id": evicted_id,
            }
        entries.sort(key=lambda value: value[1])
        return {
            "inserted": True,
            "evicted": evicted_id >= 0,
            "evicted_id": evicted_id,
        }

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
        *,
        item_id: int = -1,
    ) -> tuple[torch.Tensor, dict[str, float | int | bool]]:
        feature = feature.detach().float().reshape(1, -1)
        text_features = text_features.detach().float()
        logits = logit_scale * feature @ text_features.T
        probabilities = logits.softmax(dim=-1)
        entropy = self._entropy(probabilities.squeeze(0))
        prediction = int(logits.argmax(dim=1).item())
        positive_event = self._update_positive(
            self.positive_cache,
            prediction,
            feature,
            entropy,
            self.positive_capacity,
            item_id,
        )
        normalized_entropy = entropy / math.log2(self.num_classes)
        negative_event: dict[str, bool | int] = {
            "inserted": False,
            "evicted": False,
            "evicted_id": -1,
        }
        if 0.2 < normalized_entropy < 0.5:
            negative_event = self._update_negative(
                self.negative_cache,
                prediction,
                feature,
                entropy,
                probabilities,
                self.negative_capacity,
                item_id,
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
            "item_id": item_id,
            "base_prediction": prediction,
            "adapted_prediction": int(output.argmax(dim=1).item()),
            "entropy": entropy,
            "normalized_entropy": normalized_entropy,
            "positive_inserted": positive_event["inserted"],
            "positive_evicted": positive_event["evicted"],
            "positive_evicted_id": positive_event["evicted_id"],
            "negative_inserted": negative_event["inserted"],
            "negative_evicted": negative_event["evicted"],
            "negative_evicted_id": negative_event["evicted_id"],
            "positive_cache_size": sum(len(items) for items in self.positive_cache.values()),
            "negative_cache_size": sum(len(items) for items in self.negative_cache.values()),
        }
        return adapted_probabilities, decision


def _cache_provenance(
    cache: dict[int, list[tuple]], metric_mask: np.ndarray
) -> tuple[int, int, int]:
    known = 0
    ood = 0
    untracked = 0
    for entries in cache.values():
        for item in entries:
            item_id = int(item[-1])
            if 0 <= item_id < len(metric_mask):
                if metric_mask[item_id]:
                    known += 1
                else:
                    ood += 1
            else:
                untracked += 1
    return known, ood, untracked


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
    decisions: list[dict[str, float | int | bool]] = []
    for item_id, feature in enumerate(features):
        adapted, decision = adapter.process(
            torch.from_numpy(feature), text, logit_scale, item_id=item_id
        )
        probabilities.append(adapted.squeeze(0).numpy())
        decisions.append(decision)
    probability_array = np.asarray(probabilities, dtype=np.float32)
    metric_mask = np.ones(len(targets), dtype=bool) if metric_mask is None else np.asarray(metric_mask, dtype=bool)
    if len(metric_mask) != len(targets):
        raise ValueError("metric_mask must have one entry per stream item")
    metrics = classification_metrics(probability_array[metric_mask], targets[metric_mask])

    known = metric_mask
    ood = ~known

    def event_mask(name: str) -> np.ndarray:
        return np.asarray([bool(item[name]) for item in decisions], dtype=bool)

    def event_id_mask(name: str) -> np.ndarray:
        return np.asarray(
            [
                0 <= int(item[name]) < len(metric_mask)
                and bool(metric_mask[int(item[name])])
                for item in decisions
            ],
            dtype=bool,
        )

    def rate(values: np.ndarray, mask: np.ndarray) -> float:
        return float(values[mask].mean()) if mask.any() else 0.0

    positive_inserted = event_mask("positive_inserted")
    negative_inserted = event_mask("negative_inserted")
    positive_evicted = event_mask("positive_evicted")
    negative_evicted = event_mask("negative_evicted")
    positive_evicted_known = event_id_mask("positive_evicted_id")
    negative_evicted_known = event_id_mask("negative_evicted_id")
    positive_cache_known, positive_cache_ood, positive_cache_untracked = _cache_provenance(
        adapter.positive_cache, metric_mask
    )
    negative_cache_known, negative_cache_ood, negative_cache_untracked = _cache_provenance(
        adapter.negative_cache, metric_mask
    )
    metrics.update(
        {
            "samples": int(metric_mask.sum()),
            "total_samples": len(targets),
            "known_samples": int(known.sum()),
            "ood_samples": int(ood.sum()),
            "positive_cache_size": float(decisions[-1]["positive_cache_size"]) if decisions else 0.0,
            "negative_cache_size": float(decisions[-1]["negative_cache_size"]) if decisions else 0.0,
            "positive_inserted_count": int(positive_inserted.sum()),
            "positive_inserted_known_count": int((positive_inserted & known).sum()),
            "positive_inserted_ood_count": int((positive_inserted & ood).sum()),
            "negative_inserted_count": int(negative_inserted.sum()),
            "negative_inserted_known_count": int((negative_inserted & known).sum()),
            "negative_inserted_ood_count": int((negative_inserted & ood).sum()),
            "positive_evicted_count": int(positive_evicted.sum()),
            "positive_evicted_known_count": int((positive_evicted_known & positive_evicted).sum()),
            "positive_evicted_ood_count": int((positive_evicted & ~positive_evicted_known).sum()),
            "negative_evicted_count": int(negative_evicted.sum()),
            "negative_evicted_known_count": int((negative_evicted_known & negative_evicted).sum()),
            "negative_evicted_ood_count": int((negative_evicted & ~negative_evicted_known).sum()),
            "positive_cache_known_size": positive_cache_known,
            "positive_cache_ood_size": positive_cache_ood,
            "positive_cache_untracked_size": positive_cache_untracked,
            "negative_cache_known_size": negative_cache_known,
            "negative_cache_ood_size": negative_cache_ood,
            "negative_cache_untracked_size": negative_cache_untracked,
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
            "prediction_change_rate_known": rate(
                np.asarray(
                    [item["base_prediction"] != item["adapted_prediction"] for item in decisions],
                    dtype=bool,
                ),
                known,
            ),
            "prediction_change_rate_ood": rate(
                np.asarray(
                    [item["base_prediction"] != item["adapted_prediction"] for item in decisions],
                    dtype=bool,
                ),
                ood,
            ),
        }
    )
    return TDAResult(metrics=metrics, probabilities=probability_array, decisions=decisions)

