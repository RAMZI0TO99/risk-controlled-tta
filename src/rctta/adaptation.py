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
            "shift": shift_score <= effective_shift_threshold,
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
    """Visual-anchor updates with bounded residual logits over frozen text logits."""

    def __init__(
        self,
        base_prototypes: torch.Tensor,
        max_updates_per_class: int = 64,
        *,
        visual_anchors: torch.Tensor | None = None,
        visual_residual_scale: float = 1.0,
        max_logit_delta: float = 1.0,
    ) -> None:
        self.base = F.normalize(base_prototypes.detach().float(), dim=-1)
        visual_base = self.base if visual_anchors is None else visual_anchors
        self.visual_base = F.normalize(visual_base.detach().float(), dim=-1)
        if self.visual_base.shape != self.base.shape:
            raise ValueError("visual_anchors must have the same shape as base_prototypes")
        self.visual_current = self.visual_base.clone()
        self.current = self.visual_current
        self.update_counts = torch.zeros(self.base.shape[0], dtype=torch.long, device=self.base.device)
        self.max_updates_per_class = max_updates_per_class
        self.visual_residual_scale = float(visual_residual_scale)
        self.max_logit_delta = float(max_logit_delta)

    def logits(self, image_features: torch.Tensor, scale: float | torch.Tensor) -> torch.Tensor:
        scale_tensor = torch.as_tensor(scale, dtype=image_features.dtype, device=image_features.device)
        base_logits = scale_tensor * image_features @ self.base.to(image_features.device).T
        visual_delta = self.visual_residual_scale * (
            image_features @ self.visual_current.to(image_features.device).T
            - image_features @ self.visual_base.to(image_features.device).T
        )
        visual_delta = visual_delta.clamp(-self.max_logit_delta, self.max_logit_delta)
        return base_logits + visual_delta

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
        old = self.visual_current[pseudo_label].clone()
        candidate = F.normalize((1.0 - ema_rate) * old + ema_rate * feature, dim=-1)
        candidate = _project_to_anchor(candidate, self.visual_base[pseudo_label], cosine_floor)
        self.visual_current[pseudo_label] = candidate
        self.update_counts[pseudo_label] += 1
        return {"updated": True, "drift": self.drift(pseudo_label)}

    def drift(self, class_index: int | None = None) -> float:
        if class_index is None:
            if int(self.update_counts.sum().item()) == 0:
                return 0.0
            current = self.visual_current
            base = self.visual_base
        else:
            if int(self.update_counts[class_index].item()) == 0:
                return 0.0
            current = self.visual_current[class_index]
            base = self.visual_base[class_index]
        cosine = (current * base).sum(dim=-1).clamp(-1.0, 1.0)
        return float((1.0 - cosine).mean())

