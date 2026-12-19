"""Summarize the locked corruption and OOD stress matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LOCKED_SEEDS = (17, 23, 29, 31, 37)
LOCKED_METHODS = {"tda", "gated"}
KNOWN_METRICS = {
    "known_accuracy": "accuracy",
    "known_ece": "ece",
    "known_brier": "brier",
}
OOD_METRICS = ("ood_auroc", "ood_fpr95")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def paired_bootstrap(values: np.ndarray, resamples: int, seed: int) -> tuple[float, float, float]:
    if len(values) == 0:
        raise ValueError("Cannot bootstrap an empty paired sample")
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        means[index] = rng.choice(values, size=len(values), replace=True).mean()
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(lower), float(upper)


def validate_locked_matrix(frame: pd.DataFrame, lock: dict) -> None:
    if lock.get("status") != "locked":
        raise ValueError("The evaluation lock is not marked locked")
    required = {
        "dataset",
        "scenario",
        "stream_order",
        "seed",
        "method",
        "accuracy",
        "ece",
        "brier",
        "ood_auroc",
        "ood_fpr95",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns from stress summary: {sorted(missing)}")
    locked_methods = set(lock["methods"])
    if locked_methods != LOCKED_METHODS:
        raise ValueError(f"Expected the locked methods {sorted(LOCKED_METHODS)}, found {sorted(locked_methods)}")
    methods = set(frame["method"])
    if methods != LOCKED_METHODS:
        raise ValueError(f"Expected TDA and gated rows, found {sorted(methods)}")
    locked_seeds = tuple(int(seed) for seed in lock["seeds"])
    if locked_seeds != LOCKED_SEEDS:
        raise ValueError(f"Expected the five-seed lock {LOCKED_SEEDS}, found {locked_seeds}")
    seeds = tuple(sorted(int(seed) for seed in frame["seed"].unique()))
    if seeds != tuple(sorted(locked_seeds)):
        raise ValueError(f"Expected locked seeds {locked_seeds}, found {seeds}")
    expected_scenarios = {
        f"{corruption}_s{lock['stress_streams']['corruption_severity']}"
        for corruption in lock["stress_streams"]["corruptions"]
    }
    expected_scenarios.update(
        f"ood_{int(level * 100):02d}" for level in lock["stress_streams"]["ood_contamination_levels"]
    )
    scenarios = set(frame["scenario"])
    if scenarios != expected_scenarios:
        raise ValueError(f"Expected locked stress scenarios {sorted(expected_scenarios)}, found {sorted(scenarios)}")
    expected = (
        len(lock["datasets"])
        * len(expected_scenarios)
        * len(lock["stream_orders"])
        * len(locked_seeds)
        * len(LOCKED_METHODS)
    )
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} locked stress rows, found {len(frame)}")
    duplicates = frame.duplicated(["dataset", "scenario", "stream_order", "seed", "method"])
    if duplicates.any():
        raise ValueError("Stress summary contains duplicate dataset/scenario/order/seed/method rows")


def paired_records(frame: pd.DataFrame, lock: dict) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    grouped = frame.groupby(["dataset", "scenario", "stream_order"], sort=True)
    for (dataset, scenario, order), group in grouped:
        indexed = group.pivot(index="seed", columns="method")
        for public_metric, column in KNOWN_METRICS.items():
            differences = (
                indexed[(column, "tda")] - indexed[(column, "gated")]
            ).dropna().to_numpy(dtype=np.float64)
            mean, lower, upper = paired_bootstrap(
                differences,
                int(lock["confidence_intervals"]["resamples"]),
                int(lock["confidence_intervals"]["seed"]),
            )
            records.append(
                {
                    "dataset": dataset,
                    "scenario": scenario,
                    "stream_order": order,
                    "metric": public_metric,
                    "comparison": "tda_minus_gated",
                    "n_pairs": len(differences),
                    "mean_difference": mean,
                    "ci_lower": lower,
                    "ci_upper": upper,
                }
            )
        if not scenario.startswith("ood_"):
            continue
        for metric in OOD_METRICS:
            values = group.groupby("seed", sort=True)[metric].first().dropna().to_numpy(dtype=np.float64)
            method_values = group.groupby("seed", sort=True)[metric].agg(list)
            if any(len({round(float(value), 12) for value in values_for_seed}) != 1 for values_for_seed in method_values):
                raise ValueError(f"OOD metric {metric} differs between methods for {dataset} {scenario} {order}")
            mean, lower, upper = paired_bootstrap(
                values,
                int(lock["confidence_intervals"]["resamples"]),
                int(lock["confidence_intervals"]["seed"]),
            )
            records.append(
                {
                    "dataset": dataset,
                    "scenario": scenario,
                    "stream_order": order,
                    "metric": metric,
                    "comparison": "shared_seed_mean",
                    "n_pairs": len(values),
                    "mean_difference": mean,
                    "ci_lower": lower,
                    "ci_upper": upper,
                }
            )
    return records


def main() -> int:
    args = parse_args()
    lock = yaml.safe_load(args.lock.read_text(encoding="utf-8"))
    frame = pd.read_csv(args.summary)
    validate_locked_matrix(frame, lock)
    records = paired_records(frame, lock)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(args.output.with_suffix(".csv"), index=False)
    print(json.dumps(records, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
