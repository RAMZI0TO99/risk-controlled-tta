"""Feature-level online adaptation evaluation for the pilot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from .adaptation import PrototypeState, ReliabilityGate
from .metrics import classification_metrics


@dataclass(frozen=True)
class CalibratedGate:
    source_mean: np.ndarray
    shift_threshold: float
    class_means: np.ndarray
    class_shift_thresholds: np.ndarray
    confidence_threshold: float
    agreement_threshold: float
    ood_threshold: float
    ood_dev_auroc: float | None = None


def embedding_ood_scores(features: np.ndarray, text_features: np.ndarray) -> np.ndarray:
    image = F.normalize(torch.from_numpy(features).float(), dim=-1)
    text = F.normalize(torch.from_numpy(text_features).float(), dim=-1)
    return (1.0 - (image @ text.T).max(dim=1).values).numpy()


def _ood_threshold(known_scores: np.ndarray, unknown_scores: np.ndarray) -> tuple[float, float]:
    scores = np.concatenate([known_scores, unknown_scores])
    labels = np.concatenate([np.zeros(len(known_scores)), np.ones(len(unknown_scores))])
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores)
    finite = np.isfinite(thresholds)
    if not np.any(finite):
        return float(np.quantile(known_scores, 0.95)), float(roc_auc_score(labels, scores))
    utility = true_positive_rate - false_positive_rate
    utility[~finite] = -np.inf
    index = int(np.argmax(utility))
    return float(thresholds[index]), float(roc_auc_score(labels, scores))


def _precision_threshold(confidence: np.ndarray, correct: np.ndarray, target_precision: float) -> float:
    order = np.argsort(-confidence)
    ordered_correct = correct[order].astype(np.float64)
    cumulative_precision = np.cumsum(ordered_correct) / np.arange(1, len(order) + 1)
    valid = np.flatnonzero(cumulative_precision >= target_precision)
    if len(valid) == 0:
        return 1.0
    return float(confidence[order[valid[-1]]])


def calibrate_gate(
    source_features: np.ndarray,
    source_probabilities: np.ndarray,
    source_targets: np.ndarray,
    *,
    shift_quantile: float = 0.90,
    confidence_quantile: float = 0.10,
    agreement_threshold: float = 1.0,
    ood_quantile: float = 0.95,
    ood_probabilities: np.ndarray | None = None,
    known_ood_scores: np.ndarray | None = None,
    unknown_ood_scores: np.ndarray | None = None,
    min_pseudolabel_precision: float | None = 0.90,
) -> CalibratedGate:
    features = F.normalize(torch.from_numpy(source_features).float(), dim=-1).numpy()
    mean = features.mean(axis=0)
    mean = mean / max(np.linalg.norm(mean), 1e-12)
    shift_scores = 1.0 - features @ mean
    class_count = int(source_targets.max()) + 1
    class_means = np.repeat(mean[None, :], class_count, axis=0)
    class_shift_thresholds = np.full(class_count, float(np.quantile(shift_scores, shift_quantile)))
    for class_index in range(class_count):
        class_mask = source_targets == class_index
        if np.any(class_mask):
            class_mean = features[class_mask].mean(axis=0)
            class_mean = class_mean / max(np.linalg.norm(class_mean), 1e-12)
            class_distances = 1.0 - features[class_mask] @ class_mean
            class_means[class_index] = class_mean
            class_shift_thresholds[class_index] = np.quantile(class_distances, shift_quantile)
    confidence = source_probabilities.max(axis=1)
    predictions = source_probabilities.argmax(axis=1)
    correct = predictions == source_targets
    correct_confidence = confidence[correct]
    confidence_pool = correct_confidence if len(correct_confidence) else confidence
    if min_pseudolabel_precision is None:
        confidence_threshold = float(np.quantile(confidence_pool, confidence_quantile))
    else:
        confidence_threshold = _precision_threshold(confidence, correct, min_pseudolabel_precision)
    ood_scores = 1.0 - confidence if known_ood_scores is None else known_ood_scores
    ood_dev_auroc = None
    if unknown_ood_scores is not None:
        ood_threshold, ood_dev_auroc = _ood_threshold(ood_scores, unknown_ood_scores)
    elif ood_probabilities is not None:
        ood_threshold, ood_dev_auroc = _ood_threshold(ood_scores, 1.0 - ood_probabilities.max(axis=1))
    else:
        ood_threshold = float(np.quantile(ood_scores, ood_quantile))
    return CalibratedGate(
        source_mean=mean.astype(np.float32),
        shift_threshold=0.0,
        class_means=class_means.astype(np.float32),
        class_shift_thresholds=class_shift_thresholds.astype(np.float32),
        confidence_threshold=confidence_threshold,
        agreement_threshold=agreement_threshold,
        ood_threshold=ood_threshold,
        ood_dev_auroc=ood_dev_auroc,
    )


def evaluate_gated_stream(
    *,
    features: np.ndarray,
    base_probabilities: np.ndarray,
    targets: np.ndarray,
    text_features: np.ndarray,
    logit_scale: float,
    calibrated: CalibratedGate,
    ema_rate: float,
    anchor_cosine_floor: float,
    max_updates_per_class: int,
    agreements: np.ndarray | None = None,
    ood_scores: np.ndarray | None = None,
    require_prediction_consistency: bool = True,
    enable_updates: bool = True,
    metric_mask: np.ndarray | None = None,
) -> dict[str, object]:
    state = PrototypeState(torch.from_numpy(text_features).float(), max_updates_per_class)
    gate = ReliabilityGate(
        calibrated.shift_threshold,
        calibrated.confidence_threshold,
        calibrated.agreement_threshold,
        calibrated.ood_threshold,
    )
    probabilities: list[np.ndarray] = []
    decisions: list[dict[str, float | bool | str]] = []
    base_predictions = base_probabilities.argmax(axis=1)
    agreements = np.ones(len(features), dtype=np.float32) if agreements is None else agreements
    ood_scores = 1.0 - base_probabilities.max(axis=1) if ood_scores is None else ood_scores

    for index, (feature_array, base_probability) in enumerate(zip(features, base_probabilities, strict=True)):
        feature = F.normalize(torch.from_numpy(feature_array).float(), dim=-1)
        confidence = float(base_probability.max())
        ood_score = float(ood_scores[index])
        predicted_class = int(base_predictions[index])
        class_mean = torch.from_numpy(calibrated.class_means[predicted_class]).float()
        shift_score = float(1.0 - torch.dot(feature, class_mean))
        shift_threshold = float(calibrated.class_shift_thresholds[predicted_class])
        decision = gate.decide(
            shift_score=shift_score,
            confidence=confidence,
            agreement=float(agreements[index]),
            ood_score=ood_score,
            shift_threshold=shift_threshold,
        )
        adapted_logits = state.logits(feature.unsqueeze(0), logit_scale)
        adapted_probability = torch.softmax(adapted_logits, dim=-1).squeeze(0).numpy()
        adapted_prediction = int(adapted_probability.argmax())
        base_prediction = int(base_predictions[index])
        consistent = not require_prediction_consistency or adapted_prediction == base_prediction
        effective_adapt = decision.adapt and consistent and enable_updates
        probabilities.append(adapted_probability if effective_adapt else base_probability)
        update = state.update(
            feature,
            base_prediction,
            ema_rate=ema_rate,
            cosine_floor=anchor_cosine_floor,
            allowed=effective_adapt,
        )
        decisions.append(
            {
                "adapt": effective_adapt,
                "reason": decision.reason if consistent else decision.reason + ",prediction_mismatch",
                "shift_score": decision.shift_score,
                "confidence": decision.confidence,
                "agreement": decision.agreement,
                "ood_score": decision.ood_score,
                "updated": update["updated"],
                "drift": update["drift"],
            }
        )

    probabilities_array = np.asarray(probabilities, dtype=np.float32)
    metric_mask = np.ones(len(targets), dtype=bool) if metric_mask is None else metric_mask
    metrics = classification_metrics(probabilities_array[metric_mask], targets[metric_mask])
    metrics.update(
        {
            "samples": int(metric_mask.sum()),
            "adaptation_rate": float(np.mean([item["adapt"] for item in decisions])),
            "update_rate": float(np.mean([item["updated"] for item in decisions])),
            "final_prototype_drift": state.drift(),
        }
    )
    return {"metrics": metrics, "probabilities": probabilities_array, "decisions": decisions}

