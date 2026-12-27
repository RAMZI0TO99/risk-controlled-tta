"""The two phases must reject the same unsafe or ineffective paired streams."""

import copy
from pathlib import Path

import pytest

from rctta.provenance import loaded_yaml, lock_sha256
from rctta.v04_acceptance import assess_pairs
from rctta.v04_heldout import verify_v04_heldout_lock
from rctta.v04_protocol import verify_v04_protocol_lock
from scripts.replay_v04_development_policy import replay

ROOT = Path(__file__).parents[1]
DEV = ROOT / "configs/v0.4.0_protocol_lock.yaml"
HELD = ROOT / "configs/v0.4.0_heldout_lock.yaml"


def test_phases_bind_one_acceptance_contract():
    development, heldout = loaded_yaml(DEV), loaded_yaml(HELD)
    assert development["acceptance"] == heldout["acceptance"]
    assert development["acceptance"]["min_known_prediction_change_rate"] == 0.0001
    assert heldout["heldout"]["evaluation_allowed"] is False
    for lock in (development, heldout):
        assert {"src/rctta/protocol.py", "src/rctta/v04_acceptance.py"} <= set(
            lock["provenance"]["code_files"]
        )


@pytest.mark.parametrize("path", [DEV, HELD])
@pytest.mark.parametrize(
    "field,value",
    [
        ("max_ood_updates", 1),
        ("max_ood_admissions", 1),
        ("max_ood_cache_occupancy", 1),
        ("safe_rejection_requires_no_ood", False),
        ("min_known_prediction_change_rate", 0),
        ("max_prototype_drift", 0.1),
        ("prediction_change_policy", None),
    ],
)
def test_rehash_cannot_relax_the_policy(path, field, value):
    lock = loaded_yaml(path)
    lock["acceptance"][field] = value
    lock["provenance"]["lock_sha256"] = lock_sha256(lock)
    with pytest.raises(ValueError, match="acceptance"):
        if path == DEV:
            verify_v04_protocol_lock(lock, root=ROOT, lock_path=path)
        else:
            verify_v04_heldout_lock(lock, root=ROOT, lock_path=path, verify_external_inputs=False)


def pair(phase, *, ood=0, admitted=0, updates=0, changed=0):
    identity = {
        "evaluation_phase": phase,
        "dataset": "cifar100",
        "scenario": "clean",
        "stream_order": "random",
        "seed": 17,
        "known_count": 10,
        "ood_count": ood,
        "contamination": "ood_05" if ood else "clean",
        "ood_source": "cifar10" if ood else None,
        "stream_item_ids": [f"cifar100:{i}" for i in range(10)]
        + [f"cifar10:{i}" for i in range(ood)],
    }
    scores = {"accuracy": 0.8, "ece": 0.1, "brier": 0.25}
    metrics = dict(
        scores,
        known_samples=10,
        ood_samples=ood,
        total_samples=10 + ood,
        accepted_known_count=admitted,
        updated_known_count=updates,
        rejected_known_count=10 - admitted,
        accepted_ood_count=0,
        updated_ood_count=0,
        rejected_ood_count=ood,
        ood_cache_occupancy=0,
        known_prediction_change_rate=changed / 10,
        final_prototype_drift=0.001 if updates else 0.0,
    )
    actions = (
        metrics.copy()
        if phase == "held_out"
        else {
            "known_count": 10,
            "ood_count": ood,
            "total_count": 10 + ood,
            "accepted_known_count": admitted,
            "updated_known_count": updates,
            "accepted_ood_count": 0,
            "updated_ood_count": 0,
            "ood_cache_occupancy": 0,
            "known_prediction_change_rate": changed / 10,
            "prediction_change_known_count": changed,
        }
    )
    return [
        dict(identity, method="frozen", metrics=scores),
        dict(identity, method="gated", metrics=metrics, actions=actions),
    ]


@pytest.fixture(params=["development", "held_out"])
def phase(request):
    return request.param


RULES = loaded_yaml(HELD)["acceptance"]


@pytest.mark.parametrize(
    "args,passed",
    [
        ({}, True),
        ({"ood": 1}, False),
        ({"admitted": 1}, False),
        ({"admitted": 1, "updates": 1}, False),
        ({"admitted": 1, "updates": 1, "changed": 1}, True),
        ({"ood": 1, "admitted": 1, "updates": 1, "changed": 1}, True),
    ],
)
def test_change_or_safe_rejection(phase, args, passed):
    summary, errors = assess_pairs(pair(phase, **args), RULES)
    assert (not any(errors.values())) == passed
    assert summary["change_rule_failed"] == int(not passed)


@pytest.mark.parametrize(
    "field", ["accepted_ood_count", "updated_ood_count", "ood_cache_occupancy"]
)
@pytest.mark.parametrize("value", [1, 0.5, False, "0", None])
def test_change_never_bypasses_ood_limits(phase, field, value):
    rows = pair(phase, ood=1, admitted=1, updates=1, changed=1)
    for side in ("metrics", "actions"):
        rows[1][side][field] = value
    summary, errors = assess_pairs(rows, RULES)
    assert errors["gated_ood_safety"]
    assert summary["ood_safety_violations"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("known_prediction_change_rate", float("nan")),
        ("known_prediction_change_rate", -1),
        ("known_prediction_change_rate", True),
        ("known_prediction_change_rate", 1.1),
        ("accepted_known_count", 0.2),
        ("updated_known_count", False),
        ("rejected_known_count", 9),
        ("ood_samples", 1),
        ("total_samples", 9),
        ("final_prototype_drift", 0.021),
        ("final_prototype_drift", -0.01),
    ],
)
def test_malformed_or_unsafe_telemetry_fails_closed(phase, field, value):
    rows = pair(phase)
    rows[1]["metrics"][field] = value
    if field in rows[1]["actions"]:
        rows[1]["actions"][field] = value
    assert any(assess_pairs(rows, RULES)[1].values())


def test_every_pair_must_pass(phase):
    rows = pair(phase) + pair(phase, ood=1)
    summary, errors = assess_pairs(rows, RULES)
    assert summary["change_rule_passed"] == summary["change_rule_failed"] == 1
    assert errors["prediction_change_acceptance"]
    for broken in ([], rows[1:], rows + rows, rows[:-1]):
        assert any(assess_pairs(broken, RULES)[1].values())


def test_report_requires_matching_telemetry_and_order(phase):
    rows = pair(phase)
    for field in (
        "accepted_ood_count",
        "updated_ood_count",
        "ood_cache_occupancy",
        "updated_known_count",
    ):
        broken = copy.deepcopy(rows)
        del broken[1]["actions"][field]
        assert any(assess_pairs(broken, RULES)[1].values())
    rows[1]["stream_item_ids"] = rows[1]["stream_item_ids"][::-1]
    assert assess_pairs(rows, RULES)[1]["receipt_schema"]


@pytest.mark.parametrize("field,value", [("accuracy", 0.78), ("ece", 0.13), ("brier", 0.28)])
def test_both_phases_enforce_frozen_margins(phase, field, value):
    rows = pair(phase)
    rows[1]["metrics"][field] = value
    if phase == "held_out":
        rows[1]["actions"][field] = value
    assert assess_pairs(rows, RULES)[1]["noninferiority_margins"]


def test_no_ood_updates_alone_cannot_establish_safe_rejection():
    rows = []
    for seed, options in enumerate(
        ({}, {"ood": 1}, {"admitted": 1, "updates": 1}, {"admitted": 1, "updates": 1, "changed": 1})
    ):
        rows.extend(dict(row, seed=seed) for row in pair("development", **options))
    report = replay(rows, RULES)
    assert report["decision"] == "NO_GO"
    assert report["change_rule_passed"] == 2
    assert report["failures_with_ood"] == report["failures_without_ood"] == 1
    assert report["known_update_rows"] == 2
    assert report["known_change_rows"] == 1
    assert report["ood_safety_violations"] == 0


@pytest.mark.parametrize("field", ["ood_adaptation_rate", "ood_update_rate"])
def test_zero_counts_cannot_mask_positive_ood_rates(phase, field):
    rows = pair(phase, ood=1, admitted=1, updates=1, changed=1)
    for side in ("metrics", "actions"):
        rows[1][side][field] = 1.0
    assert assess_pairs(rows, RULES)[1]["gated_ood_safety"]


def test_change_with_no_updates_cannot_pass(phase):
    rows = pair(phase, changed=1)
    assert assess_pairs(rows, RULES)[1]["prediction_change_acceptance"]
    for side in ("metrics", "actions"):
        rows[1][side]["known_prediction_change_rate"] = 0.00001
    assert assess_pairs(rows, RULES)[1]["prediction_change_acceptance"]


def test_exact_point_margins_are_inclusive(phase):
    rows = pair(phase)
    rows[1]["metrics"].update(accuracy=0.79, ece=0.12, brier=0.27)
    if phase == "held_out":
        rows[1]["actions"] = rows[1]["metrics"].copy()
    assert not any(assess_pairs(rows, RULES)[1].values())
