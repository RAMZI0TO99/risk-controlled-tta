"""Locked prompt mappings and template normalization for supported datasets."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PROMPT_TEMPLATE = "a photo of a {}."
DEFAULT_MAPPING_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompt_mappings.yaml"


def _normalized_name(value: object) -> str:
    return " ".join(str(value).replace("_", " ").split())


def _mapping_path(path: str | Path | None) -> Path:
    return DEFAULT_MAPPING_PATH if path is None else Path(path)


def load_prompt_mapping(path: str | Path | None = None) -> dict[str, Any] | None:
    """Load the repository prompt mapping, returning None for older packages."""

    source = _mapping_path(path)
    if not source.is_file():
        return None
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("datasets"), dict):
        raise TypeError(f"Invalid prompt mapping file: {source}")
    template = payload.get("template")
    if not isinstance(template, str) or "{}" not in template:
        raise ValueError(f"Prompt mapping template must contain '{{}}': {source}")
    return payload


def prompt_template(path: str | Path | None = None) -> str:
    mapping = load_prompt_mapping(path)
    if mapping is None:
        return DEFAULT_PROMPT_TEMPLATE
    return str(mapping["template"])


def resolve_prompt_names(
    dataset_name: str,
    source_class_names: Iterable[str],
    path: str | Path | None = None,
) -> list[str] | None:
    """Resolve source labels through the locked mapping for one dataset."""

    mapping = load_prompt_mapping(path)
    if mapping is None:
        return None
    dataset = mapping["datasets"].get(dataset_name.lower())
    if dataset is None:
        return None
    if not isinstance(dataset, dict):
        raise TypeError(f"Prompt mapping for {dataset_name} must be a mapping")
    source_names = [str(name) for name in dataset.get("source_class_names", [])]
    prompt_names = [_normalized_name(name) for name in dataset.get("prompt_class_names", [])]
    observed = [str(name) for name in source_class_names]
    if len(source_names) != len(prompt_names) or not source_names:
        raise ValueError(f"Prompt mapping for {dataset_name} has inconsistent class lists")
    if observed != source_names:
        raise ValueError(
            f"Prompt source class order mismatch for {dataset_name}: expected {source_names}, got {observed}"
        )
    if len(set(prompt_names)) != len(prompt_names):
        raise ValueError(f"Prompt mapping for {dataset_name} contains duplicate prompt names")
    return prompt_names
