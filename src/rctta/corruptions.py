"""Deterministic image corruptions for stress-test streams."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

CORRUPTIONS = ("blur", "noise", "jpeg", "low_light")


def apply_corruption(image: Image.Image, name: str, severity: int, seed: int) -> Image.Image:
    """Apply one deterministic corruption without mutating the input image."""

    if name not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption {name!r}. Choose from {CORRUPTIONS}")
    if severity not in range(1, 6):
        raise ValueError("severity must be between 1 and 5")
    image = image.convert("RGB")
    if name == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=0.6 * severity))
    if name == "jpeg":
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=max(5, 100 - 18 * severity))
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")
    if name == "low_light":
        return ImageEnhance.Brightness(image).enhance(max(0.1, 1.0 - 0.15 * severity))
    rng = np.random.default_rng(seed)
    pixels = np.asarray(image, dtype=np.float32)
    noise = rng.normal(0.0, 8.0 * severity, size=pixels.shape)
    return Image.fromarray(np.clip(pixels + noise, 0.0, 255.0).astype(np.uint8), mode="RGB")

