from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.run_v04_bounded_matrix import _selection_indices
from scripts.run_v04_heldout import _development_reserved_indices, _heldout_selection_indices

ROOT = Path(__file__).parents[1]


def test_full_pool_count_and_bounded_count_are_explicitly_distinct() -> None:
    split = json.loads((ROOT / "configs/splits/cifar100_split.json").read_text(encoding="utf-8"))
    pool = json.loads((ROOT / "configs/ood_pools/v0.4.0_ood_sources.json").read_text(encoding="utf-8"))
    bounded = yaml.safe_load((ROOT / "configs/v0.4.0_bounded.yaml").read_text(encoding="utf-8"))
    heldout = yaml.safe_load((ROOT / "configs/v0.4.0_heldout.yaml").read_text(encoding="utf-8"))

    assert len(split["target_indices"]) == pool["known_target_count"] == 3500
    assert bounded["evaluation"]["target_limit"] == 128
    assert heldout["heldout"]["development_reservation_known_count"] == 128


def test_bounded_and_heldout_selection_use_the_locked_bounded_count() -> None:
    bounded_indices = _selection_indices(10_000, 128, 0.20, 17, 32)
    reserved = _development_reserved_indices(10_000, 128)
    heldout_indices = _heldout_selection_indices(10_000, 128, 0.20, 17, 1_000_000, reserved)

    assert len(bounded_indices) == 32
    assert len(heldout_indices) == 32
    assert set(map(int, heldout_indices)).isdisjoint(reserved)
