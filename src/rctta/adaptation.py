"""Auditable reliability gating and anchor-constrained prototype updates."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GateDecision:
    adapt: bool
    shift_score: float
    confidence: float
    agreement: float
    ood_score: float
    reason: str


class ReliabilityGate:
    def __init__(
        self,
        shift_threshold: float,
        confidence_threshold: float,
        agreement_threshold: float,
        ood_threshold: float,
    ) -> None:
        self.shift_threshold = shift_threshold
        self.confidence_threshold = confidence_threshold
        self.agreement_threshold = agreement_threshold
        self.ood_threshold = ood_threshold

    def decide(
        self,
        *,
        shift_score: float,
        confidence: float,
        agreement: float,
        ood_score: float,
        shift_threshold: float | None = None,
    ) -> GateDecision:
        effective_shift_threshold = self.shift_threshold if shift_threshold is None else shift_threshold
        checks = {
            "shift": shift_score >= effective_shift_threshold,
            "confidence": confidence >= self.confidence_threshold,
            "agreement": agreement >= self.agreement_threshold,
            "ood": ood_score <= self.ood_threshold,
        }
        failed = [name for name, passed in checks.items() if not passed]
        return GateDecision(
            adapt=not failed,
            shift_score=shift_score,
            confidence=confidence,
            agreement=agreement,
            ood_score=ood_score,
            reason="passed" if not failed else "failed:" + ",".join(failed),
        )


def _project_to_anchor(candidate: torch.Tensor, anchor: torch.Tensor, cosine_floor: float) -> torch.Tensor:
    """Project a normalized vector into a cosine cap around its anchor."""

    candidate = F.normalize(candidate, dim=-1)
    anchor = F.normalize(anchor, dim=-1)
    if float(torch.sum(candidate * anchor)) >= cosine_floor:
        return candidate
    low, high = 0.0, 1.0
    for _ in range(32):
        middle = (low + high) / 2.0
        point = F.normalize((1.0 - middle) * anchor + middle * candidate, dim=-1)
        if float(torch.sum(point * anchor)) >= cosine_floor:
            low = middle
        else:
            high = middle
    return F.normalize((1.0 - low) * anchor + low * candidate, dim=-1)


class PrototypeState:
    """Mutable class prototypes with a frozen anchor and bounded updates."""

    def __init__(self, base_prototypes: torch.Tensor, max_updates_per_class: int = 64) -> None:
        self.base = F.normalize(base_prototypes.detach().float(), dim=-1)
        self.current = self.base.clone()
        self.update_counts = torch.zeros(self.base.shape[0], dtype=torch.long, device=self.base.device)
        self.max_updates_per_class = max_updates_per_class

    def logits(self, image_features: torch.Tensor, scale: float | torch.Tensor) -> torch.Tensor:
        scale_tensor = torch.as_tensor(scale, dtype=image_features.dtype, device=image_features.device)
        return scale_tensor * image_features @ self.current.to(image_features.device).T

    def update(
        self,
        image_feature: torch.Tensor,
        pseudo_label: int,
        *,
        ema_rate: float,
        cosine_floor: float,
        allowed: bool,
    ) -> dict[str, float | bool]:
        if not allowed:
            return {"updated": False, "drift": self.drift(pseudo_label)}
        if self.update_counts[pseudo_label] >= self.max_updates_per_class:
            return {"updated": False, "drift": self.drift(pseudo_label)}
        feature = F.normalize(image_feature.detach().float(), dim=-1)
        old = self.current[pseudo_label].clone()
        candidate = F.normalize((1.0 - ema_rate) * old + ema_rate * feature, dim=-1)
        candidate = _project_to_anchor(candidate, self.base[pseudo_label], cosine_floor)
        self.current[pseudo_label] = candidate
        self.update_counts[pseudo_label] += 1
        return {"updated": True, "drift": self.drift(pseudo_label)}

    def drift(self, class_index: int | None = None) -> float:
        current = self.current if class_index is None else self.current[class_index]
        base = self.base if class_index is None else self.base[class_index]
        cosine = (current * base).sum(dim=-1).clamp(-1.0, 1.0)
        return float((1.0 - cosine).mean())

