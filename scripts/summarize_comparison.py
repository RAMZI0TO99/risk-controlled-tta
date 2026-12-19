"""Summarize a locked comparison matrix with paired bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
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
    lock = args.lock.read_text(encoding="utf-8")
    if "status: locked" not in lock:
        raise ValueError("The evaluation lock is not marked locked")
    frame = pd.read_csv(args.summary)
    required = {"dataset", "stream_order", "seed", "method", "accuracy", "ece", "brier"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns from summary: {sorted(missing)}")
    methods = set(frame["method"])
    if methods != {"tda", "gated"}:
        raise ValueError(f"Expected TDA and gated rows, found {sorted(methods)}")
    records: list[dict[str, object]] = []
    metrics = ["accuracy", "ece", "brier"]
    grouped = frame.groupby(["dataset", "stream_order"], sort=True)
    for (dataset, order), group in grouped:
        indexed = group.pivot(index="seed", columns="method", values=metrics).sort_index()
        if set(indexed.columns.get_level_values("method")) != {"tda", "gated"}:
            raise ValueError(f"Incomplete method pair for {dataset} {order}")
        for metric in metrics:
            differences = (indexed[(metric, "tda")] - indexed[(metric, "gated")]).dropna().to_numpy()
            mean, lower, upper = paired_bootstrap(differences, 20000, 20261219)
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
                }
            )
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(output.with_suffix(".csv"), index=False)
    print(json.dumps(records, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

