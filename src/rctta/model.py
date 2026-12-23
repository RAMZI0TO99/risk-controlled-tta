"""Frozen OpenCLIP utilities used by the pilot evaluator."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F

DEFAULT_PROMPT_TEMPLATE = "a photo of a {}."


def build_prompts(class_names: Iterable[str], template: str = DEFAULT_PROMPT_TEMPLATE) -> list[str]:
    """Build normalized prompts from canonical class names."""

    normalized = [" ".join(name.replace("_", " ").split()) for name in class_names]
    return [template.format(name) for name in normalized]


@dataclass
class FrozenCLIP:
    """A frozen image-text model with normalized joint-space features."""

    model: torch.nn.Module
    preprocess: object
    tokenizer: object
    device: torch.device
    logit_scale: torch.Tensor

    @classmethod
    def load(
        cls,
        model_name: str = "ViT-B-16",
        pretrained: str = "openai",
        device: str = "cuda",
        precision: str = "fp16",
        force_quick_gelu: bool = True,
        cache_dir: str | Path | None = None,
    ) -> FrozenCLIP:
        resolved_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
        resolved_precision = precision if resolved_device.type == "cuda" else "fp32"
        resolved_cache_dir = (
            Path(__file__).resolve().parents[2] / ".cache" / "open_clip"
            if cache_dir is None
            else Path(cache_dir)
        )
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=resolved_device,
            precision=resolved_precision,
            force_quick_gelu=force_quick_gelu,
            cache_dir=str(resolved_cache_dir),
        )
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        tokenizer = open_clip.get_tokenizer(model_name)
        scale = model.logit_scale.detach().float().exp().cpu()
        return cls(model, preprocess, tokenizer, resolved_device, scale)

    @torch.inference_mode()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device, non_blocking=True)
        model_dtype = next(self.model.parameters()).dtype
        if images.is_floating_point():
            images = images.to(dtype=model_dtype)
        features = self.model.encode_image(images)
        return F.normalize(features.float(), dim=-1)

    @torch.inference_mode()
    def encode_text(
        self, class_names: Iterable[str], template: str = DEFAULT_PROMPT_TEMPLATE
    ) -> torch.Tensor:
        prompts = build_prompts(class_names, template)
        tokens = self.tokenizer(prompts).to(self.device)
        features = self.model.encode_text(tokens)
        return F.normalize(features.float(), dim=-1)

    def logits(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        scale = self.logit_scale.to(image_features.device, dtype=image_features.dtype)
        return scale * image_features @ text_features.to(image_features.device).T

