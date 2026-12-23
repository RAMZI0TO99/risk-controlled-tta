"""Summarize the locked clean comparison with provenance-aware intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rctta.provenance import loaded_yaml, verify_lock_provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def paired_bootstrap(values: np.ndarray, resamples: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = rng.choice(values, size=len(values), replace=True)
        means[index] = sample.mean()
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(lower), float(upper)


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock = loaded_yaml(lock_path)
    verify_lock_provenance(lock, root=root, config_path=config_path)
    frame = pd.read_csv(args.summary)
    required = {"dataset", "stream_order", "seed", "method", "accuracy", "ece", "brier"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns from summary: {sorted(missing)}")
    if set(frame["method"]) != {"tda", "gated"}:
        raise ValueError("Clean comparison must contain exactly TDA and gated rows")
    expected_rows = len(lock["datasets"]) * len(lock["stream_orders"]) * len(lock["seeds"]) * 2
    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} locked comparison rows, found {len(frame)}")
    if set(frame["dataset"].astype(str)) != {str(value) for value in lock["datasets"]}:
        raise ValueError("Comparison dataset set differs from the evaluation lock")
    if set(frame["stream_order"].astype(str)) != {str(value) for value in lock["stream_orders"]}:
        raise ValueError("Comparison order set differs from the evaluation lock")
    if set(frame["seed"].astype(int)) != {int(value) for value in lock["seeds"]}:
        raise ValueError("Comparison seed set differs from the evaluation lock")
    interval = lock.get("comparison_confidence_intervals", lock["confidence_intervals"])
    resamples = int(interval["resamples"])
    seed = int(interval["seed"])
    records: list[dict[str, object]] = []
    metrics = ["accuracy", "ece", "brier"]
    grouped = frame.groupby(["dataset", "stream_order"], sort=True)
    for group_index, ((dataset, order), group) in enumerate(grouped):
        indexed = group.pivot(index="seed", columns="method", values=metrics).sort_index()
        if set(indexed.columns.get_level_values("method")) != {"tda", "gated"}:
            raise ValueError(f"Incomplete method pair for {dataset} {order}")
        for metric_index, metric in enumerate(metrics):
            differences = (indexed[(metric, "tda")] - indexed[(metric, "gated")]).dropna().to_numpy()
            mean, lower, upper = paired_bootstrap(
                differences, resamples, seed + group_index * 1009 + metric_index
            )
            records.append(
                {
                    "dataset": dataset,
                    "stream_order": order,
                    "metric": metric,
                    "comparison": "tda_minus_gated",
                    "n_pairs": len(differences),
                    "mean_difference": mean,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_method": interval.get("method", "paired_seed_bootstrap"),
                    "lock_sha256": lock["provenance"]["lock_sha256"],
                }
            )
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(output.with_suffix(".csv"), index=False)
    print(json.dumps({"records": len(records), "resamples": resamples}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
