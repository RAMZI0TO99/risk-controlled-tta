"""Run the final fail-closed development gates before any held-out run."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from rctta.protocol import verify_heldout_lock
from rctta.provenance import loaded_yaml, verify_lock_provenance
from scripts.summarize_stress import validate_locked_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--heldout-lock", type=Path, default=Path("configs/heldout_evaluation_lock.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/dev_matrix/final_dev_gate"))
    return parser.parse_args()


def _latest_summary(root: Path, lock: dict) -> Path:
    prefix = "_".join(str(seed) for seed in lock["seeds"]) + "_"
    candidates = sorted(
        (path for path in (root / "results" / "stress_matrix").glob(f"{prefix}*/summary.csv")),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("No stress summary matching the locked seed set was found")
    return candidates[0]


def _run(command: list[str], cwd: Path) -> dict[str, object]:
    result = subprocess.run(command, check=False, cwd=cwd, capture_output=True, text=True)
    return {"command": command, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    heldout_path = args.heldout_lock if args.heldout_lock.is_absolute() else root / args.heldout_lock
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock = loaded_yaml(lock_path)
    verify_lock_provenance(lock, root=root, config_path=config_path)
    summary_path = args.summary if args.summary is not None else _latest_summary(root, lock)
    frame = pd.read_csv(summary_path)
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "status": "pass" if passed else "fail", "detail": detail})

    try:
        validate_locked_matrix(frame, lock)
        check("locked_matrix_contract", True, f"{len(frame)} rows match the locked dimensions")
    except (KeyError, ValueError) as error:
        check("locked_matrix_contract", False, str(error))

    audit_path = summary_path.parent / "receipt_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        check(
            "receipt_audit",
            audit.get("status") == "pass" and not audit.get("findings") and audit.get("blocking_findings") == 0,
            f"status={audit.get('status')} findings={len(audit.get('findings', []))}",
        )
    else:
        check("receipt_audit", False, f"missing {audit_path}")

    gated = frame[frame["method"].eq("gated")]
    contaminated = gated[gated["scenario"].astype(str).str.startswith("ood_")]
    max_ood_updates = int(lock["acceptance"]["max_ood_updates"])
    check(
        "gated_ood_updates",
        int(contaminated["updated_ood_count"].fillna(0).max()) <= max_ood_updates,
        f"max updated_ood_count={int(contaminated['updated_ood_count'].fillna(0).max())}",
    )
    max_ood_admissions = int(lock["acceptance"]["max_ood_admissions"])
    check(
        "gated_ood_admissions",
        int(contaminated["accepted_ood_count"].fillna(0).max()) <= max_ood_admissions,
        f"max accepted_ood_count={int(contaminated['accepted_ood_count'].fillna(0).max())}",
    )
    max_ood_cache = float(lock["acceptance"]["max_ood_cache_occupancy"])
    cache_column = "ood_cache_occupancy"
    observed_cache = float(contaminated[cache_column].fillna(0.0).max()) if cache_column in contaminated else 0.0
    check(
        "gated_ood_cache",
        observed_cache <= max_ood_cache,
        f"max {cache_column}={observed_cache:.8f}, bound={max_ood_cache:.8f}",
    )
    min_change = float(lock["acceptance"]["min_known_prediction_change_rate"])
    changed_rows = int((gated["known_prediction_change_rate"].fillna(0.0) >= min_change).sum())
    check("gated_prediction_changes", changed_rows > 0, f"{changed_rows} gated rows meet the minimum change rate")
    max_drift = float(lock["acceptance"]["max_prototype_drift"])
    observed_drift = float(gated["final_prototype_drift"].fillna(0.0).max())
    check("gated_drift_bound", observed_drift <= max_drift, f"max drift={observed_drift:.8f}, bound={max_drift:.8f}")

    clean_receipts = []
    for path in summary_path.parent.rglob("receipt.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("method") == "gated" and record.get("scenario") == "clean":
            clean_receipts.append(record)
    clean_failures: list[str] = []
    for record in clean_receipts:
        baseline = record.get("base_known_metrics", {})
        metrics = record.get("metrics", {})
        for metric, rule in lock["acceptance"]["metrics"].items():
            if metric not in baseline or metric not in metrics:
                clean_failures.append(f"missing {metric}")
                continue
            delta = float(metrics[metric]) - float(baseline[metric])
            margin = float(rule["margin"])
            if rule["direction"] == "maximize" and delta < -margin:
                clean_failures.append(f"{metric} delta {delta:.6f} below {-margin:.6f}")
            if rule["direction"] == "minimize" and delta > margin:
                clean_failures.append(f"{metric} delta {delta:.6f} above {margin:.6f}")
    check("clean_frozen_acceptance", not clean_failures and bool(clean_receipts), "; ".join(clean_failures[:3]) or f"{len(clean_receipts)} clean gated receipts")

    interval_path = summary_path.parent / "paired_intervals.csv"
    interval_failures: list[str] = []
    if interval_path.exists():
        intervals = pd.read_csv(interval_path)
        required = {"bootstrap_method", "estimand", "within_block_unit", "multiplicity_method", "holm_adjusted_p_value"}
        interval_failures.extend(f"missing interval column {field}" for field in required - set(intervals.columns))
        if not interval_failures:
            known = intervals[intervals["comparison"].eq("tda_minus_gated")]
            if set(known["multiplicity_method"].dropna()) != {lock["multiplicity"]["method"]}:
                interval_failures.append("known intervals do not declare Holm correction")
    else:
        interval_failures.append(f"missing {interval_path}")
    check("interval_protocol", not interval_failures, "; ".join(interval_failures) or "hierarchical and Holm metadata present")

    try:
        heldout_lock = loaded_yaml(heldout_path)
        verify_heldout_lock(heldout_lock, root=root, parent_lock=lock, parent_lock_path=lock_path)
        check("heldout_lock", True, "held-out lock is prepared and tied to the current development lock")
    except (OSError, TypeError, ValueError) as error:
        check("heldout_lock", False, str(error))

    test_result = _run([sys.executable, "-m", "pytest", "-q"], root)
    check("pytest", test_result["returncode"] == 0, f"returncode={test_result['returncode']}")
    ruff_result = _run([sys.executable, "-m", "ruff", "check", "src", "scripts", "tests"], root)
    check("ruff", ruff_result["returncode"] == 0, f"returncode={ruff_result['returncode']}")

    passed = all(check_item["status"] == "pass" for check_item in checks)
    report = {
        "status": "pass" if passed else "fail",
        "summary": str(summary_path),
        "checks": checks,
        "pytest": test_result,
        "ruff": ruff_result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(
        "# Final development gate\n\n"
        f"Status: **{report['status']}**\n\n"
        + "\n".join(f"- **{item['status']}** {item['name']} {item['detail']}" for item in checks)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "checks": checks}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
