from pathlib import Path

from rctta.config import load_config


def test_pilot_config_loads() -> None:
    config = load_config(Path(__file__).parents[1] / "configs" / "pilot.yaml")
    assert config["model"]["name"] == "ViT-B-16"
    assert config["adaptation"]["method"] == "gated_anchor_prototype"

