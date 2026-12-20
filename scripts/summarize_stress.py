"""Summarize the locked corruption and OOD stress matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rctta.metrics import expected_calibration_error, multiclass_brier_score
from rctta.provenance import file_sha256, loaded_yaml, verify_lock_provenance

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
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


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
    methods = set(frame["method"])
    if methods != locked_methods:
        raise ValueError(f"Expected locked methods {sorted(locked_methods)}, found {sorted(methods)}")
    locked_seeds = tuple(int(seed) for seed in lock["seeds"])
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
        * len(locked_methods)
    )
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} locked stress rows, found {len(frame)}")
    duplicates = frame.duplicated(["dataset", "scenario", "stream_order", "seed", "method"])
    if duplicates.any():
        raise ValueError("Stress summary contains duplicate dataset/scenario/order/seed/method rows")


def receipt_path(
    receipts_root: Path, dataset: str, scenario: str, order: str, seed: int, method: str
) -> Path:
    return receipts_root / dataset / f"{scenario}_{order}_seed{seed}_{method}" / "receipt.json"


def load_observation_blocks(
    receipts_root: Path,
    dataset: str,
    scenario: str,
    order: str,
    seeds: tuple[int, ...],
) -> list[dict[str, np.ndarray]]:
    blocks: list[dict[str, np.ndarray]] = []
    for seed in seeds:
        method_arrays: dict[str, dict[str, np.ndarray]] = {}
        for method in ("tda", "gated"):
            path = receipt_path(receipts_root, dataset, scenario, order, seed, method)
            receipt = json.loads(path.read_text(encoding="utf-8"))
            provenance = receipt.get("provenance", {})
            observations_file = provenance.get("observations_file")
            observations_hash = provenance.get("observations_sha256")
            if not observations_file or not observations_hash:
                raise ValueError(f"Missing observation provenance in {path}")
            observations_path = path.parent / observations_file
            if file_sha256(observations_path) != observations_hash:
                raise ValueError(f"Observation sidecar hash mismatch in {observations_path}")
            with np.load(observations_path) as arrays:
                method_arrays[method] = {name: arrays[name].copy() for name in arrays.files}
        tda = method_arrays["tda"]
        gated = method_arrays["gated"]
        if not np.array_equal(tda["known_targets"], gated["known_targets"]):
            raise ValueError(f"Known targets differ between methods for seed {seed}")
        if not np.array_equal(tda["ood_labels"], gated["ood_labels"]):
            raise ValueError(f"OOD labels differ between methods for seed {seed}")
        if not np.allclose(tda["ood_scores"], gated["ood_scores"], atol=1e-7, rtol=1e-7):
            raise ValueError(f"OOD scores differ between methods for seed {seed}")
        blocks.append(
            {
                "targets": tda["known_targets"].astype(np.int64),
                "tda_probabilities": tda["known_probabilities"].astype(np.float64),
                "gated_probabilities": gated["known_probabilities"].astype(np.float64),
                "ood_labels": tda["ood_labels"].astype(np.int64),
                "ood_scores": tda["ood_scores"].astype(np.float64),
            }
        )
    return blocks


def metric_value(probabilities: np.ndarray, targets: np.ndarray, metric: str) -> float:
    if metric == "accuracy":
        return float(np.mean(probabilities.argmax(axis=1) == targets))
    if metric == "ece":
        return expected_calibration_error(probabilities, targets)
    if metric == "brier":
        return multiclass_brier_score(probabilities, targets)
    raise ValueError(f"Unknown known-label metric {metric}")


def ood_metric_value(scores: np.ndarray, labels: np.ndarray, metric: str) -> float:
    from sklearn.metrics import roc_auc_score, roc_curve

    if len(np.unique(labels)) < 2:
        return float("nan")
    if metric == "ood_auroc":
        return float(roc_auc_score(labels, scores))
    if metric == "ood_fpr95":
        fpr, tpr, _ = roc_curve(labels, scores)
        at_95 = np.flatnonzero(tpr >= 0.95)
        return float(fpr[at_95[0]]) if len(at_95) else 1.0
    raise ValueError(f"Unknown OOD metric {metric}")


def within_block_differences(
    block: dict[str, np.ndarray], metric: str, resamples: int, seed: int
) -> tuple[float, np.ndarray]:
    rng = np.random.default_rng(seed)
    if metric in KNOWN_METRICS:
        targets = block["targets"]
        tda = block["tda_probabilities"]
        gated = block["gated_probabilities"]
        metric_name = KNOWN_METRICS[metric]
        point = metric_value(tda, targets, metric_name) - metric_value(gated, targets, metric_name)
        draws = np.empty(resamples, dtype=np.float64)
        for index in range(resamples):
            sampled = rng.integers(0, len(targets), size=len(targets))
            draws[index] = metric_value(tda[sampled], targets[sampled], metric_name) - metric_value(
                gated[sampled], targets[sampled], metric_name
            )
        return point, draws
    labels = block["ood_labels"]
    scores = block["ood_scores"]
    point = ood_metric_value(scores, labels, metric)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sampled = rng.integers(0, len(labels), size=len(labels))
        draws[index] = ood_metric_value(scores[sampled], labels[sampled], metric)
    return point, draws


def hierarchical_paired_bootstrap(
    blocks: list[dict[str, np.ndarray]],
    metric: str,
    resamples: int,
    within_resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    points: list[float] = []
    distributions: list[np.ndarray] = []
    for block_index, block in enumerate(blocks):
        point, draws = within_block_differences(
            block, metric, within_resamples, seed + block_index * 1009
        )
        points.append(point)
        distributions.append(draws)
    point_array = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(seed + 7919)
    distribution_array = np.asarray(distributions)
    block_indices = rng.integers(0, len(blocks), size=(resamples, len(blocks)))
    within_indices = rng.integers(0, within_resamples, size=(resamples, len(blocks)))
    bootstrap_means = distribution_array[block_indices, within_indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return float(point_array.mean()), float(lower), float(upper)


def paired_records(frame: pd.DataFrame, lock: dict, receipts_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    seeds = tuple(int(seed) for seed in lock["seeds"])
    confidence = lock["confidence_intervals"]
    if confidence["method"] != "paired_hierarchical_bootstrap":
        raise ValueError("The lock must select paired_hierarchical_bootstrap")
    resamples = int(confidence["resamples"])
    within_resamples = int(confidence["within_block_resamples"])
    base_seed = int(confidence["seed"])
    grouped = frame.groupby(["dataset", "scenario", "stream_order"], sort=True)
    for group_index, ((dataset, scenario, order), _group) in enumerate(grouped):
        blocks = load_observation_blocks(receipts_root, dataset, scenario, order, seeds)
        for metric_index, public_metric in enumerate(KNOWN_METRICS):
            mean, lower, upper = hierarchical_paired_bootstrap(
                blocks,
                public_metric,
                resamples,
                within_resamples,
                base_seed + group_index * 100003 + metric_index,
            )
            records.append(
                {
                    "dataset": dataset,
                    "scenario": scenario,
                    "stream_order": order,
                    "metric": public_metric,
                    "comparison": "tda_minus_gated",
                    "n_pairs": len(blocks),
                    "mean_difference": mean,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_method": confidence["method"],
                    "block_unit": confidence["block_unit"],
                    "within_block_unit": confidence["within_block_unit"],
                    "within_block_resamples": within_resamples,
                }
            )
        if scenario.startswith("ood_"):
            for metric_index, metric in enumerate(OOD_METRICS):
                mean, lower, upper = hierarchical_paired_bootstrap(
                    blocks,
                    metric,
                    resamples,
                    within_resamples,
                    base_seed + group_index * 100003 + 100 + metric_index,
                )
                records.append(
                    {
                        "dataset": dataset,
                        "scenario": scenario,
                        "stream_order": order,
                        "metric": metric,
                        "comparison": "shared_seed_mean",
                        "n_pairs": len(blocks),
                        "mean_difference": mean,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "bootstrap_method": confidence["method"],
                        "block_unit": confidence["block_unit"],
                        "within_block_unit": confidence["within_block_unit"],
                        "within_block_resamples": within_resamples,
                    }
                )
    return records


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock = loaded_yaml(lock_path)
    verify_lock_provenance(lock, root=root, config_path=config_path)
    frame = pd.read_csv(args.summary)
    validate_locked_matrix(frame, lock)
    receipts_root = args.summary.parent.parent
    records = paired_records(frame, lock, receipts_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(records).to_csv(args.output.with_suffix(".csv"), index=False)
    print(json.dumps({"records": len(records), "method": lock["confidence_intervals"]["method"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
