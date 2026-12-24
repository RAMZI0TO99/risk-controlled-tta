"""Compare a candidate locked stress run against a baseline stress run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COMPARISON_METRICS: dict[str, list[str]] = {
    "tda": [
        "accuracy",
        "ece",
        "brier",
        "prediction_change_rate",
    ],
    "gated": [
        "accuracy",
        "ece",
        "brier",
        "known_prediction_change_rate",
        "known_update_rate",
        "final_prototype_drift",
    ],
}
KEY_COLUMNS = ["dataset", "scenario", "stream_order", "seed", "method"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261219)
    return parser.parse_args()


def _run_lock_sha256(run_root: Path) -> str:
    receipts = sorted(run_root.rglob("receipt.json"))
    if not receipts:
        return "unavailable"
    payload = json.loads(receipts[0].read_text(encoding="utf-8"))
    return str(payload.get("provenance", {}).get("lock_sha256", "unavailable"))


def _paired_bootstrap_diff(
    baseline: np.ndarray, candidate: np.ndarray, *, resamples: int, seed: int
) -> tuple[float, float, float, float, float]:
    diffs = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(resamples, len(diffs)))
    boot_means = diffs[indices].mean(axis=1)
    lower, upper = np.quantile(boot_means, [0.025, 0.975])
    return (
        float(np.mean(baseline)),
        float(np.mean(candidate)),
        float(np.mean(diffs)),
        float(lower),
        float(upper),
    )


def _safety_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    gated = frame[frame["method"].eq("gated")]
    contaminated = gated[gated["scenario"].astype(str).str.startswith("ood_")]
    return {
        "max_updated_ood_count": int(pd.to_numeric(contaminated["updated_ood_count"]).max()),
        "max_accepted_ood_count": int(pd.to_numeric(contaminated["accepted_ood_count"]).max()),
        "max_ood_cache_occupancy": int(pd.to_numeric(contaminated["ood_cache_occupancy"]).max()),
        "max_prototype_drift": float(pd.to_numeric(gated["final_prototype_drift"]).max()),
    }


def _fmt_delta(mean: float, lower: float, upper: float) -> str:
    return f"{mean:+.4f} [{lower:+.4f}, {upper:+.4f}]"


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    baseline_path = (
        args.baseline_summary if args.baseline_summary.is_absolute() else root / args.baseline_summary
    )
    candidate_path = (
        args.candidate_summary if args.candidate_summary.is_absolute() else root / args.candidate_summary
    )
    output_stem = args.output if args.output.is_absolute() else root / args.output

    baseline_df = pd.read_csv(baseline_path)
    candidate_df = pd.read_csv(candidate_path)
    merged = baseline_df.merge(
        candidate_df,
        on=KEY_COLUMNS,
        how="inner",
        suffixes=("_base", "_cand"),
        validate="one_to_one",
    )
    if len(merged) != len(baseline_df) or len(merged) != len(candidate_df):
        raise ValueError(
            f"Summary key mismatch: baseline={len(baseline_df)}, candidate={len(candidate_df)}, matched={len(merged)}"
        )

    manifest_mismatches = int(
        (
            merged["scenario_manifest_sha256_base"].astype(str)
            != merged["scenario_manifest_sha256_cand"].astype(str)
        ).sum()
    )

    records: list[dict[str, object]] = []
    seed_counter = 0

    for (dataset, scenario, method), group in merged.groupby(
        ["dataset", "scenario", "method"], sort=True
    ):
        method_str = str(method)
        for metric in COMPARISON_METRICS[method_str]:
            seed_counter += 1
            ordered = group.sort_values(["stream_order", "seed"])
            b_mean, c_mean, diff_mean, ci_lo, ci_hi = _paired_bootstrap_diff(
                ordered[f"{metric}_base"].to_numpy(dtype=np.float64),
                ordered[f"{metric}_cand"].to_numpy(dtype=np.float64),
                resamples=args.resamples,
                seed=args.seed + seed_counter * 1009,
            )
            records.append(
                {
                    "scope": "both_orders",
                    "dataset": str(dataset),
                    "scenario": str(scenario),
                    "stream_order": "both",
                    "method": method_str,
                    "metric": metric,
                    "n_pairs": len(ordered),
                    "scale20_mean": b_mean,
                    "scale4_mean": c_mean,
                    "scale4_minus_scale20": diff_mean,
                    "ci_lower": ci_lo,
                    "ci_upper": ci_hi,
                    "bootstrap_method": "paired_item_key_seed_bootstrap",
                    "resamples": args.resamples,
                }
            )

    for (dataset, scenario, order, method), group in merged.groupby(
        ["dataset", "scenario", "stream_order", "method"], sort=True
    ):
        method_str = str(method)
        for metric in COMPARISON_METRICS[method_str]:
            seed_counter += 1
            ordered = group.sort_values(["seed"])
            b_mean, c_mean, diff_mean, ci_lo, ci_hi = _paired_bootstrap_diff(
                ordered[f"{metric}_base"].to_numpy(dtype=np.float64),
                ordered[f"{metric}_cand"].to_numpy(dtype=np.float64),
                resamples=args.resamples,
                seed=args.seed + seed_counter * 1009,
            )
            records.append(
                {
                    "scope": "per_order",
                    "dataset": str(dataset),
                    "scenario": str(scenario),
                    "stream_order": str(order),
                    "method": method_str,
                    "metric": metric,
                    "n_pairs": len(ordered),
                    "scale20_mean": b_mean,
                    "scale4_mean": c_mean,
                    "scale4_minus_scale20": diff_mean,
                    "ci_lower": ci_lo,
                    "ci_upper": ci_hi,
                    "bootstrap_method": "paired_item_key_seed_bootstrap",
                    "resamples": args.resamples,
                }
            )

    tda_rows = merged[merged["method"].eq("tda")]
    tda_primary_max_abs_delta = float(
        max(
            np.max(
                np.abs(
                    tda_rows[f"{metric}_cand"].to_numpy(dtype=np.float64)
                    - tda_rows[f"{metric}_base"].to_numpy(dtype=np.float64)
                )
            )
            for metric in ("accuracy", "ece", "brier")
        )
    )

    baseline_run = str(baseline_df["run_id"].iloc[0])
    candidate_run = str(candidate_df["run_id"].iloc[0])
    safety_base = _safety_summary(baseline_df)
    safety_cand = _safety_summary(candidate_df)

    def _rel(path: Path) -> str:
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    payload = {
        "baseline_run": baseline_run,
        "candidate_run": candidate_run,
        "baseline_summary": _rel(baseline_path),
        "candidate_summary": _rel(candidate_path),
        "baseline_lock_sha256": _run_lock_sha256(baseline_path.parent),
        "candidate_lock_sha256": _run_lock_sha256(candidate_path.parent),
        "rows_baseline": len(baseline_df),
        "rows_candidate": len(candidate_df),
        "matched_keys": len(merged),
        "scenario_manifest_mismatches": manifest_mismatches,
        "comparison_metrics": COMPARISON_METRICS,
        "resamples": args.resamples,
        "safety": {
            "scale20": safety_base,
            "scale4": safety_cand,
        },
        "tda_primary_max_abs_delta": tda_primary_max_abs_delta,
        "records": records,
    }

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    if output_stem.suffix in {".csv", ".json", ".md"}:
        base_prefix = str(output_stem.with_suffix(""))
    else:
        base_prefix = str(output_stem)
    csv_out = Path(f"{base_prefix}.csv")
    json_out = Path(f"{base_prefix}.json")
    md_out = Path(f"{base_prefix}.md")

    pd.DataFrame(records).to_csv(csv_out, index=False)
    json_out.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    gated_both = {
        (row["dataset"], row["scenario"], row["metric"]): row
        for row in records
        if row["scope"] == "both_orders" and row["method"] == "gated"
    }
    pairs = sorted({(row["dataset"], row["scenario"]) for row in records if row["scope"] == "both_orders"})
    md_lines = [
        "# Scale-4 versus scale-20 locked stress comparison",
        "",
        f"- Baseline run: `{baseline_run}`",
        f"- Candidate run: `{candidate_run}`",
        f"- Matched rows: {len(merged)} of {len(baseline_df)} baseline and {len(candidate_df)} candidate rows",
        f"- Scenario-manifest mismatches: {manifest_mismatches}",
        f"- Paired bootstrap resamples: {args.resamples}",
        f"- Max TDA primary metric abs delta: {tda_primary_max_abs_delta:.12f}",
        "",
        "The two runs use identical dataset, scenario, order, seed, method, and stream-manifest keys.",
        "",
        "## Gated primary metric deltas",
        "",
        "| Dataset | Scenario | Accuracy delta | ECE delta | Brier delta |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for dataset, scenario in pairs:
        acc = gated_both[(dataset, scenario, "accuracy")]
        ece = gated_both[(dataset, scenario, "ece")]
        brier = gated_both[(dataset, scenario, "brier")]
        md_lines.append(
            f"| {dataset} | {scenario} | "
            f"{_fmt_delta(acc['scale4_minus_scale20'], acc['ci_lower'], acc['ci_upper'])} | "
            f"{_fmt_delta(ece['scale4_minus_scale20'], ece['ci_lower'], ece['ci_upper'])} | "
            f"{_fmt_delta(brier['scale4_minus_scale20'], brier['ci_lower'], brier['ci_upper'])} |"
        )
    md_lines.extend(
        [
            "",
            "## Safety invariants",
            "",
            "| Run | Max OOD updates | Max OOD admissions | Max OOD cache occupancy | Max gated drift |",
            "| --- | ---: | ---: | ---: | ---: |",
            (
                f"| scale20 | {safety_base['max_updated_ood_count']} | {safety_base['max_accepted_ood_count']} | "
                f"{safety_base['max_ood_cache_occupancy']} | {safety_base['max_prototype_drift']:.6f} |"
            ),
            (
                f"| scale4 | {safety_cand['max_updated_ood_count']} | {safety_cand['max_accepted_ood_count']} | "
                f"{safety_cand['max_ood_cache_occupancy']} | {safety_cand['max_prototype_drift']:.6f} |"
            ),
            "",
            "This development comparison contrasts the historical scale-20 baseline against the v0.2.0 scale-4 candidate.",
            "",
        ]
    )
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "matched_keys": len(merged),
                "records": len(records),
                "scenario_manifest_mismatches": manifest_mismatches,
                "tda_primary_max_abs_delta": tda_primary_max_abs_delta,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
