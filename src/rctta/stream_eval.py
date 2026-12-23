"""Feature-level online adaptation evaluation for the pilot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .adaptation import PrototypeState, ReliabilityGate
from .metrics import classification_metrics

GATED_ACTION_METRICS = (
    "total_samples",
    "known_samples",
    "ood_samples",
    "accepted_known_count",
    "accepted_ood_count",
    "updated_known_count",
    "updated_ood_count",
    "rejected_known_count",
    "rejected_ood_count",
    "known_adaptation_rate",
    "ood_adaptation_rate",
    "known_update_rate",
    "ood_update_rate",
    "known_prediction_change_rate",
    "ood_prediction_change_rate",
    "known_inference_adapted_count",
    "ood_inference_adapted_count",
    "rejected_shift_known_count",
    "rejected_shift_ood_count",
    "rejected_confidence_known_count",
    "rejected_confidence_ood_count",
    "rejected_agreement_known_count",
    "rejected_agreement_ood_count",
    "rejected_ood_known_count",
    "rejected_ood_ood_count",
    "ood_cache_occupancy",
)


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
    if unknown_ood_scores is not None:
        raise ValueError("source-only calibration forbids unknown_ood_scores")
    ood_scores = 1.0 - confidence if known_ood_scores is None else np.asarray(known_ood_scores)
    if len(ood_scores) == 0:
        raise ValueError("source-only OOD calibration requires known source scores")
    ood_threshold = float(np.quantile(ood_scores, ood_quantile))
    ood_dev_auroc = None
    return CalibratedGate(
        source_mean=mean.astype(np.float32),
        shift_threshold=float(np.quantile(shift_scores, shift_quantile)),
        class_means=class_means.astype(np.float32),
        class_shift_thresholds=class_shift_thresholds.astype(np.float32),
        confidence_threshold=confidence_threshold,
        agreement_threshold=agreement_threshold,
        ood_threshold=ood_threshold,
        ood_dev_auroc=ood_dev_auroc,
    )


def _gated_action_metrics(
    decisions: list[dict[str, float | bool | str | int]], metric_mask: np.ndarray
) -> dict[str, float | int]:
    known = np.asarray(metric_mask, dtype=bool)
    ood = ~known
    adapted = np.asarray([bool(item["adapt"]) for item in decisions], dtype=bool)
    updated = np.asarray([bool(item["updated"]) for item in decisions], dtype=bool)
    changed = np.asarray([bool(item["prediction_change"]) for item in decisions], dtype=bool)
    inference_adapted = np.asarray(
        [bool(item["inference_adapted"]) for item in decisions], dtype=bool
    )

    def rate(values: np.ndarray, mask: np.ndarray) -> float:
        return float(values[mask].mean()) if mask.any() else 0.0

    metrics: dict[str, float | int] = {
        "total_samples": len(decisions),
        "known_samples": int(known.sum()),
        "ood_samples": int(ood.sum()),
        "accepted_known_count": int((adapted & known).sum()),
        "accepted_ood_count": int((adapted & ood).sum()),
        "updated_known_count": int((updated & known).sum()),
        "updated_ood_count": int((updated & ood).sum()),
        "rejected_known_count": int((~adapted & known).sum()),
        "rejected_ood_count": int((~adapted & ood).sum()),
        "known_adaptation_rate": rate(adapted, known),
        "ood_adaptation_rate": rate(adapted, ood),
        "known_update_rate": rate(updated, known),
        "ood_update_rate": rate(updated, ood),
        "known_prediction_change_rate": rate(changed, known),
        "ood_prediction_change_rate": rate(changed, ood),
        "known_inference_adapted_count": int((inference_adapted & known).sum()),
        "ood_inference_adapted_count": int((inference_adapted & ood).sum()),
        "ood_cache_occupancy": 0,
    }
    for reason in ("shift", "confidence", "agreement", "ood"):
        failed = np.asarray(
            [
                str(item["reason"]).startswith("failed:")
                and reason in str(item["reason"]).split(":", 1)[1].split(",")
                for item in decisions
            ],
            dtype=bool,
        )
        metrics[f"rejected_{reason}_known_count"] = int((failed & known).sum())
        metrics[f"rejected_{reason}_ood_count"] = int((failed & ood).sum())
    return metrics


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
    visual_residual_scale: float = 1.0,
    max_logit_delta: float = 1.0,
    agreements: np.ndarray | None = None,
    ood_scores: np.ndarray | None = None,
    enable_updates: bool = True,
    metric_mask: np.ndarray | None = None,
) -> dict[str, object]:
    state = PrototypeState(
        torch.from_numpy(text_features).float(),
        max_updates_per_class,
        visual_anchors=torch.from_numpy(calibrated.class_means).float(),
        visual_residual_scale=visual_residual_scale,
        max_logit_delta=max_logit_delta,
    )
    gate = ReliabilityGate(
        calibrated.shift_threshold,
        calibrated.confidence_threshold,
        calibrated.agreement_threshold,
        calibrated.ood_threshold,
    )
    probabilities: list[np.ndarray] = []
    decisions: list[dict[str, float | bool | str | int]] = []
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
        has_updates = int(state.update_counts.sum().item()) > 0
        use_adapted_inference = bool(decision.ood_score <= calibrated.ood_threshold)
        if use_adapted_inference and has_updates:
            adapted_logits = state.logits(feature.unsqueeze(0), logit_scale)
            emitted_probability = torch.softmax(adapted_logits, dim=-1).squeeze(0).numpy()
        else:
            emitted_probability = base_probability
        emitted_prediction = int(emitted_probability.argmax())
        base_prediction = int(base_predictions[index])
        effective_adapt = decision.adapt and enable_updates
        probabilities.append(emitted_probability)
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
                "inference_adapted": use_adapted_inference,
                "prediction_change": emitted_prediction != base_prediction,
                "predicted_class": base_prediction,
                "reason": decision.reason,
                "shift_score": decision.shift_score,
                "confidence": decision.confidence,
                "agreement": decision.agreement,
                "ood_score": decision.ood_score,
                "updated": update["updated"],
                "drift": update["drift"],
            }
        )

    probabilities_array = np.asarray(probabilities, dtype=np.float32)
    metric_mask = (
        np.ones(len(targets), dtype=bool)
        if metric_mask is None
        else np.asarray(metric_mask, dtype=bool)
    )
    if len(metric_mask) != len(targets):
        raise ValueError("metric_mask must have one entry per stream item")
    metrics = classification_metrics(probabilities_array[metric_mask], targets[metric_mask])
    metrics.update(
        {
            "samples": int(metric_mask.sum()),
            "adaptation_rate": float(np.mean([item["adapt"] for item in decisions])),
            "update_rate": float(np.mean([item["updated"] for item in decisions])),
            "final_prototype_drift": state.drift(),
        }
    )
    metrics.update(_gated_action_metrics(decisions, metric_mask))
    return {"metrics": metrics, "probabilities": probabilities_array, "decisions": decisions}

