from pathlib import Path

import pytest

from rctta.prompts import prompt_template, resolve_prompt_names
from rctta.v03_protocol import assert_dirichlet_alpha_changes_statistics, validate_prompt_mapping

PROMPT_MAPPING = Path(__file__).parents[1] / "configs" / "prompt_mappings.yaml"


def test_locked_eurosat_prompt_mapping_and_template() -> None:
    source_names = [
        "AnnualCrop",
        "Forest",
        "HerbaceousVegetation",
        "Highway",
        "Industrial",
        "Pasture",
        "PermanentCrop",
        "Residential",
        "River",
        "SeaLake",
    ]
    resolved = resolve_prompt_names("eurosat", source_names, PROMPT_MAPPING)
    assert resolved is not None
    assert resolved[:2] == ["Annual Crop Land", "Forest"]
    assert prompt_template(PROMPT_MAPPING) == "a photo of a {}."


def test_locked_prompt_mapping_rejects_source_order_mismatch() -> None:
    with pytest.raises(ValueError, match="source class order mismatch"):
        resolve_prompt_names("eurosat", ["Forest", "AnnualCrop"], PROMPT_MAPPING)


def test_all_v03_prompt_lists_are_locked_and_cifar100_is_complete() -> None:
    mapping = validate_prompt_mapping(PROMPT_MAPPING)
    cifar100 = mapping["datasets"]["cifar100"]
    assert len(cifar100["source_class_names"]) == 100
    assert len(cifar100["prompt_class_names"]) == 100
    assert cifar100["prompt_class_names"][1] == "aquarium fish"


def test_true_dirichlet_contract_changes_statistics() -> None:
    values = assert_dirichlet_alpha_changes_statistics()
    assert values["low_alpha_concentration"] > values["high_alpha_concentration"]
