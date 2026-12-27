"""Shared receipt-level gates for v0.4 development, held-out and archive replay."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

from .protocol import prediction_change_acceptance
from .provenance import canonical_hash

# Pin the exact prepared acceptance block at c081f6e, including metric margins.
# Recomputing a lock's self-hash must not silently authorize different rules.
POLICY_SHA256 = "cb1f7725563717def6afd22526c76dddc3deba063cc321d1495d6e3410ea0626"
SUMMARY_FIELDS = (
    "dataset",
    "method",
    "scenario",
    "contamination",
    "ood_source",
    "stream_order",
    "seed",
    "known_count",
    "ood_count",
    "accuracy",
    "macro_f1",
    "ece",
    "brier",
    "updated_ood_count",
    "accepted_ood_count",
    "rejected_known_count",
    "rejected_ood_count",
    "known_prediction_change_rate",
    "ood_prediction_change_rate",
    "ood_cache_occupancy",
    "final_prototype_drift",
)
OOD_FIELDS = ("accepted_ood_count", "updated_ood_count", "ood_cache_occupancy")
PAIR_FIELDS = ("dataset", "scenario", "contamination", "ood_source", "stream_order", "seed")


def verify_acceptance(lock: dict) -> None:
    if canonical_hash(lock.get("acceptance")) != POLICY_SHA256:
        raise ValueError("v0.4 acceptance differs from the prepared policy")
    files = lock["provenance"].get("code_files")
    if not isinstance(files, list) or not {
        "src/rctta/protocol.py",
        "src/rctta/v04_acceptance.py",
    } <= set(files):
        raise ValueError("v0.4 acceptance policy code is not bound")


def _number(value: object) -> bool:
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _counts_match(record: dict, metrics: dict, actions: dict) -> bool:
    known, ood = record.get("known_count"), record.get("ood_count")
    if type(known) is not int or type(ood) is not int or known <= 0 or ood < 0:
        return False
    counts = {"known": known, "ood": ood, "total": known + ood}
    for name, expected in counts.items():
        value = metrics.get(f"{name}_samples")
        if type(value) is not int or value != expected:
            return False
    for name, size in (("known", known), ("ood", ood)):
        accepted, updated, rejected = (
            metrics.get(f"{action}_{name}_count") for action in ("accepted", "updated", "rejected")
        )
        if any(type(value) is not int for value in (accepted, updated, rejected)):
            return False
        if not 0 <= updated <= accepted <= size or accepted + rejected != size:
            return False
    if record.get("evaluation_phase") == "held_out":
        return canonical_hash(actions) == canonical_hash(metrics)
    # The bounded runner stores counts under different names and computes
    # action telemetry directly from the underlying decisions.
    for name, expected in counts.items():
        value = actions.get(f"{name}_count")
        if type(value) is not int or value != expected:
            return False
    required = {"accepted_known_count", "updated_known_count", "known_prediction_change_rate"}
    if not required <= actions.keys():
        return False
    shared = actions.keys() & metrics.keys()
    if canonical_hash({k: actions[k] for k in shared}) != canonical_hash(
        {k: metrics[k] for k in shared}
    ):
        return False
    changed = actions.get("prediction_change_known_count")
    return (
        type(changed) is int
        and 0 <= changed <= known
        and changed / known == metrics.get("known_prediction_change_rate")
    )


def _margin_errors(frozen: dict, gated: dict, rules: dict) -> list[str]:
    errors = []
    for name, rule in rules["metrics"].items():
        base, value = frozen.get(name), gated.get(name)
        if not _number(base) or not _number(value):
            errors.append(f"{name} is missing or non-finite")
            continue
        # Compare the serialized decimals so equality at the margin stays inclusive.
        delta = Decimal(str(value)) - Decimal(str(base))
        loss = -delta if rule["direction"] == "maximize" else delta
        if loss > Decimal(str(rule["margin"])):
            errors.append(f"{name} regression {loss:.6g} exceeds {rule['margin']}")
    return errors


def assess_pairs(records: list[dict], rules: dict) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Check every paired stream. Each error category independently vetoes acceptance."""
    errors = {
        name: []
        for name in (
            "receipt_schema",
            "gated_ood_safety",
            "prediction_change_acceptance",
            "noninferiority_margins",
        )
    }
    summary = {
        "gated_rows": 0,
        "change_rule_passed": 0,
        "change_rule_failed": 0,
        "failures_with_ood": 0,
        "failures_without_ood": 0,
        "safe_rejection_rows": 0,
        "known_change_rows": 0,
        "known_update_rows": 0,
        "ood_safety_violations": 0,
    }
    if canonical_hash(rules) != POLICY_SHA256:
        errors["prediction_change_acceptance"].append("invalid v0.4 acceptance policy")
        return summary, errors
    pairs: dict[tuple, dict[str, dict[str, Any]]] = {}
    for row in records:
        key = tuple(row.get(field) for field in PAIR_FIELDS)
        method = row.get("method")
        if (
            method not in ("frozen", "gated")
            or type(key[-1]) is not int
            or any(not isinstance(x, str) for x in (key[0], key[1], key[2], key[4]))
            or (key[3] is not None and not isinstance(key[3], str))
        ):
            errors["receipt_schema"].append(f"invalid stream identity {key}")
            continue
        pair = pairs.setdefault(key, {})
        if method in pair:
            errors["receipt_schema"].append(f"{key}: duplicate {method} receipt")
        pair[method] = row
    if not pairs:
        errors["receipt_schema"].append("no paired streams")
    for key, pair in pairs.items():
        if set(pair) != {"frozen", "gated"}:
            errors["receipt_schema"].append(f"{key}: missing frozen or gated receipt")
            continue
        frozen, gated = pair["frozen"], pair["gated"]
        summary["gated_rows"] += 1
        if (
            gated.get("evaluation_phase") not in ("development", "held_out")
            or not gated.get("stream_item_ids")
            or any(
                gated.get(k) != frozen.get(k)
                for k in ("evaluation_phase", "stream_item_ids", "known_count", "ood_count")
            )
        ):
            errors["receipt_schema"].append(f"{key}: paired stream order, phase or counts differ")
        metrics = gated.get("metrics")
        actions = gated.get("actions")
        metrics = metrics if isinstance(metrics, dict) else {}
        actions = actions if isinstance(actions, dict) else {}
        unsafe = [
            name
            for name in OOD_FIELDS
            if any(
                type(data.get(name)) is not int or data[name] != 0 for data in (metrics, actions)
            )
        ]
        for name in ("ood_adaptation_rate", "ood_update_rate"):
            if any(
                name in data and (not _number(data[name]) or data[name] != 0)
                for data in (metrics, actions)
            ):
                unsafe.append(name)
        if unsafe:
            summary["ood_safety_violations"] += 1
            errors["gated_ood_safety"].append(f"{key}: expected zero OOD telemetry for {unsafe}")
        drift = metrics.get("final_prototype_drift")
        if not _number(drift) or not 0 <= drift <= rules["max_prototype_drift"]:
            errors["gated_ood_safety"].append(f"{key}: invalid or excessive prototype drift")
        rate = metrics.get("known_prediction_change_rate")
        valid_rate = _number(rate) and 0 <= rate <= 1
        if not _counts_match(gated, metrics, actions):
            errors["gated_ood_safety"].append(f"{key}: inconsistent gated actions or counts")
            passed, reason = False, "invalid action telemetry"
        elif not valid_rate:
            passed, reason = False, "invalid emitted prediction-change rate"
        elif rate > 0 and (
            metrics["updated_known_count"] == 0
            or round(rate * metrics["known_samples"]) / metrics["known_samples"] != rate
        ):
            # Each stream starts frozen. A top-1 change needs a prior update
            # and must represent an integer number of emitted predictions.
            passed, reason = False, "change rate contradicts known updates or sample count"
        else:
            passed, reason = prediction_change_acceptance(metrics, rules)
            summary["known_update_rows"] += int(metrics["updated_known_count"] > 0)
            summary["known_change_rows"] += int(rate > 0)
        if passed:
            summary["change_rule_passed"] += 1
            summary["safe_rejection_rows"] += int(rate < rules["min_known_prediction_change_rate"])
        else:
            summary["change_rule_failed"] += 1
            summary["failures_with_ood" if gated.get("ood_count") else "failures_without_ood"] += 1
            errors["prediction_change_acceptance"].append(f"{key}: {reason}")
        reference = frozen.get("metrics")
        for error in _margin_errors(
            reference if isinstance(reference, dict) else {}, metrics, rules
        ):
            errors["noninferiority_margins"].append(f"{key}: {error}")
    return summary, errors
