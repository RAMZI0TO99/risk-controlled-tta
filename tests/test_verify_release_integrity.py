import hashlib
import importlib.util
import io
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rctta.metrics import classification_metrics
from rctta.protocol import holm_adjust, manifest_hash
from rctta.provenance import canonical_hash, file_sha256, save_npz_with_hash


def _load_verifier():
    module_path = Path(__file__).parents[1] / "scripts" / "verify_release_integrity.py"
    spec = importlib.util.spec_from_file_location("verify_release_integrity_module", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VRI = _load_verifier()


def _write_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return file_sha256(path)


def _make_synthetic_cifar_tar(path: Path, labels: list[int]) -> tuple[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = pickle.dumps({b"labels": labels})
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("cifar-10-batches-py/test_batch")
        info.size = len(raw)
        archive.addfile(info, io.BytesIO(raw))
    labels_sha = hashlib.sha256(np.asarray(labels, dtype=np.int64).tobytes()).hexdigest()
    return file_sha256(path), labels_sha


def _build_synthetic_heldout_env(tmp_path: Path, *, scenario: str = "clean") -> dict:
    root = tmp_path
    eurosat_split = {
        "dataset": "eurosat",
        "calibration_indices": [0, 1, 2, 3],
        "target_indices": [4, 5],
        "unused_indices": [6, 7, 8, 9],
        "label_count": 10,
        "labels_sha256": hashlib.sha256(np.arange(10, dtype=np.int64).tobytes()).hexdigest(),
    }
    eurosat_split["manifest_sha256"] = manifest_hash(eurosat_split)
    _write_json(root / "configs" / "splits" / "eurosat_split.json", eurosat_split)

    heldout_split = {
        "dataset": "eurosat",
        "role": "heldout_target",
        "parent_manifest_sha256": eurosat_split["manifest_sha256"],
        "heldout_indices": [6, 7, 8, 9],
        "heldout_count": 4,
        "calibration_overlap_count": 0,
        "development_target_overlap_count": 0,
    }
    heldout_split["manifest_sha256"] = manifest_hash(heldout_split)
    heldout_split_file_sha = _write_json(
        root / "configs" / "splits" / "eurosat_heldout_split.json", heldout_split
    )

    cifar_labels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    cifar_tar_sha, cifar_labels_sha = _make_synthetic_cifar_tar(
        root / "data" / "raw" / "cifar10" / "cifar-10-python.tar.gz", cifar_labels
    )

    ho_root = root / "results" / "heldout_matrix" / "heldout_test"
    receipt_dir = ho_root / "eurosat" / f"{scenario}_random_seed41_gated"
    receipt_dir.mkdir(parents=True, exist_ok=True)

    source_calibration = {
        "manifest": "configs/splits/eurosat_split.json",
        "manifest_sha256": eurosat_split["manifest_sha256"],
        "heldout_target_manifest": "configs/splits/eurosat_heldout_split.json",
        "heldout_target_manifest_sha256": heldout_split_file_sha,
        "item_count": 4,
        "features_sha256": "a" * 64,
        "pool_artifact_sha256": "b" * 64,
        "target_overlap_count": 0,
    }
    calibration = {
        "shift_threshold": 0.2,
        "class_shift_thresholds": [0.2, 0.2],
        "confidence_threshold": 0.8,
        "agreement_threshold": 1.0,
        "ood_threshold": 0.5,
    }
    calib_path = ho_root / "eurosat" / "calibration_seed41.json"
    calib_sha = _write_json(calib_path, {**calibration, "source_calibration": source_calibration})

    base_probs = np.array(
        [[0.9, 0.1], [0.1, 0.9], [0.85, 0.15], [0.15, 0.85]], dtype=np.float32
    )
    known_probs = base_probs.copy()
    known_targets = np.array([0, 1, 0, 1], dtype=np.int16)

    contract: dict[str, object] = {
        "order": "random",
        "seed": 41,
        "scenario_manifest_sha256": "c" * 64,
    }
    if scenario == "ood_20":
        level = 0.2
        sel_seed = 41020
        expected_n = int(np.ceil(level / (1.0 - level) * 4))
        selected = np.random.default_rng(sel_seed).permutation(len(cifar_labels))[:expected_n]
        sel_payload = {
            "target_dataset": "eurosat",
            "source_dataset": "cifar10",
            "source_count": len(cifar_labels),
            "source_labels_sha256": cifar_labels_sha,
            "contamination_level": level,
            "known_count": 4,
            "selection_seed": sel_seed,
            "selected_indices": selected.tolist(),
        }
        sel_payload["manifest_sha256"] = manifest_hash(sel_payload)
        sel_path = ho_root / "selection_manifests" / "cifar10_ood_20_seed41.json"
        sel_file_sha = _write_json(sel_path, sel_payload)
        contract["ood_contamination_level"] = level
        contract["ood_selection_manifest"] = sel_path.relative_to(root).as_posix()
        contract["ood_selection_manifest_sha256"] = sel_file_sha
        dataset_item_ids = np.concatenate([np.array([6, 7, 8, 9], dtype=np.int64), selected])
        item_source = np.array([0, 0, 0, 0] + [1] * len(selected), dtype=np.int8)
        ood_labels = item_source.copy()
        total_n = 4 + len(selected)
        ood_n = len(selected)
    else:
        dataset_item_ids = np.array([6, 7, 8, 9], dtype=np.int64)
        item_source = np.zeros(4, dtype=np.int8)
        ood_labels = np.zeros(4, dtype=np.int8)
        total_n = 4
        ood_n = 0

    obs = {
        "stream_indices": np.arange(total_n, dtype=np.int64),
        "stream_item_ids": np.arange(total_n, dtype=np.int64),
        "dataset_item_ids": dataset_item_ids,
        "item_source": item_source,
        "known_targets": known_targets,
        "ood_labels": ood_labels,
        "ood_scores": np.zeros(total_n, dtype=np.float32),
        "base_known_probabilities": base_probs,
        "known_probabilities": known_probs,
        "action_adapt": np.zeros(total_n, dtype=np.int8),
        "action_updated": np.zeros(total_n, dtype=np.int8),
        "action_prediction_change": np.zeros(total_n, dtype=np.int8),
        "action_inference_adapted": np.ones(total_n, dtype=np.int8),
    }
    obs_path = receipt_dir / "observations.npz"
    obs_sha = save_npz_with_hash(obs_path, obs)

    base_m = classification_metrics(base_probs.astype(np.float64), known_targets.astype(np.int64))
    gated_m = dict(base_m)
    gated_m.update(
        {
            "known_samples": 4,
            "ood_samples": ood_n,
            "total_samples": total_n,
            "samples": total_n,
            "accepted_known_count": 0,
            "accepted_ood_count": 0,
            "updated_known_count": 0,
            "updated_ood_count": 0,
            "rejected_known_count": 4,
            "rejected_ood_count": ood_n,
            "known_prediction_change_rate": 0.0,
            "ood_prediction_change_rate": 0.0,
            "known_inference_adapted_count": 4,
            "ood_inference_adapted_count": ood_n,
            "ood_cache_occupancy": 0,
            "positive_cache_ood_size": 0,
            "negative_cache_ood_size": 0,
            "final_prototype_drift": 0.0,
        }
    )

    p_raw = 1.0 / (VRI.NONINFERIORITY_RESAMPLES + 1)
    adj, _ = holm_adjust([p_raw, p_raw, p_raw], alpha=0.05)
    multiplicity = {
        "method": "holm",
        "alpha": 0.05,
        "family": "dataset_scenario_order",
        "family_id": f"eurosat:{scenario}:random",
        "test": "paired_hierarchical_noninferiority_bootstrap",
        "resamples": VRI.NONINFERIORITY_RESAMPLES,
        "within_block_resamples": VRI.NONINFERIORITY_WITHIN_RESAMPLES,
        "seed": VRI.NONINFERIORITY_SEED,
        "metric_p_values": {"accuracy": p_raw, "ece": p_raw, "brier": p_raw},
        "metric_holm_adjusted_p_values": {
            "accuracy": float(adj[0]),
            "ece": float(adj[1]),
            "brier": float(adj[2]),
        },
        "holm_adjusted_p_value": float(np.max(adj)),
        "holm_reject_all": True,
    }

    receipt = {
        "evaluation_phase": "held_out",
        "run_id": "heldout_test",
        "dataset": "eurosat",
        "scenario": scenario,
        "stream_order": "random",
        "seed": 41,
        "method": "gated",
        "known_samples": 4,
        "ood_samples": ood_n,
        "total_samples": total_n,
        "manifest_sha256": "c" * 64,
        "scenario_manifest_sha256": "c" * 64,
        "threshold_artifact": calib_path.relative_to(root).as_posix(),
        "threshold_artifact_sha256": calib_sha,
        "source_calibration": source_calibration,
        "calibration": calibration,
        "stream_contract": contract,
        "base_known_metrics": base_m,
        "metrics": gated_m,
        "acceptance_checks": {
            "accuracy_margin": True,
            "ece_margin": True,
            "brier_margin": True,
            "ood_updates_zero": True,
            "ood_admissions_zero": True,
            "ood_cache_zero": True,
            "prototype_drift_bound": True,
            "prediction_change_or_safe_rejection": scenario != "ood_20",
            "noninferiority_holm": True,
        },
        "multiplicity": multiplicity,
        "provenance": {
            "lock_sha256": "1" * 64,
            "parent_lock_sha256": "2" * 64,
            "config_sha256": "3" * 64,
            "code_sha256": "4" * 64,
            "git_revision": "deadbeef",
            "git_dirty": False,
            "config_path": "configs/pilot.yaml",
            "observations_file": "observations.npz",
            "observations_sha256": obs_sha,
        },
    }
    receipt_path = receipt_dir / "receipt.json"
    _write_json(receipt_path, receipt)

    summary_row = {
        key: receipt[key]
        for key in ("run_id", "dataset", "scenario", "stream_order", "seed", "method")
    }
    summary_row.update(
        {
            key: receipt["metrics"].get(key)
            for key in (
                "accuracy",
                "macro_f1",
                "ece",
                "brier",
                "samples",
                "known_count",
                "ood_count",
                "final_prototype_drift",
                "known_prediction_change_rate",
                "updated_ood_count",
                "accepted_ood_count",
                "ood_cache_occupancy",
            )
        }
    )
    summary_row["known_count"] = receipt.get("known_count", receipt["known_samples"])
    summary_row["ood_count"] = receipt.get("ood_count", receipt["ood_samples"])
    summary_row["holm_adjusted_p_value"] = multiplicity["holm_adjusted_p_value"]
    summary_row["holm_reject_all"] = multiplicity["holm_reject_all"]
    summary_row["scenario_manifest_sha256"] = receipt["scenario_manifest_sha256"]
    _write_json(ho_root / "summary.json", [summary_row])
    pd.DataFrame([summary_row]).to_csv(ho_root / "summary.csv", index=False)

    pi_rows = [
        {
            "dataset": "eurosat",
            "scenario": scenario,
            "stream_order": "random",
            "metric": m,
            "mean_difference": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "p_value": p_raw,
            "holm_adjusted_p_value": float(adj[i]),
            "holm_reject": True,
        }
        for i, m in enumerate(VRI.NONINFERIORITY_METRICS)
    ]
    _write_json(ho_root / "paired_intervals.json", pi_rows)
    pd.DataFrame(pi_rows).to_csv(ho_root / "paired_intervals.csv", index=False)

    heldout_lock = {
        "datasets": ["eurosat"],
        "methods": ["gated"],
        "stream_orders": ["random"],
        "seeds": [41],
        "heldout": {"scenarios": [scenario]},
        "multiplicity": {"method": "holm", "alpha": 0.05, "family": "dataset_scenario_order"},
        "acceptance": {
            "metrics": {
                "accuracy": {"direction": "maximize", "margin": 0.01},
                "ece": {"direction": "minimize", "margin": 0.02},
                "brier": {"direction": "minimize", "margin": 0.02},
            },
            "max_ood_updates": 0,
            "max_ood_admissions": 0,
            "max_ood_cache_occupancy": 0,
            "max_prototype_drift": 0.02,
            "min_known_prediction_change_rate": 0.0001,
            "prediction_change_policy": "change_or_safe_rejection",
            "safe_rejection_requires_no_ood": True,
        },
        "provenance": {
            "lock_sha256": "1" * 64,
            "parent_lock_sha256": "2" * 64,
            "config_sha256": "3" * 64,
            "code_sha256": "4" * 64,
            "artifacts": {"data/raw/cifar10/cifar-10-python.tar.gz": cifar_tar_sha},
        },
    }
    return {
        "root": root,
        "ho_root": ho_root,
        "receipt_path": receipt_path,
        "obs_path": obs_path,
        "obs": obs,
        "receipt": receipt,
        "heldout_lock": heldout_lock,
    }


def test_full_release_deep_integrity_passes_when_results_present(tmp_path: Path) -> None:
    root = Path(__file__).parents[1].resolve()
    dev_root = root / "results" / "stress_matrix" / "final_v0.2.0_scale4_dev"
    heldout_root = root / "results" / "heldout_matrix" / "heldout_ae50615446d3"
    if not dev_root.is_dir() or not heldout_root.is_dir():
        pytest.skip("Full regenerated v0.2.0 results directories not present in source-only checkout")
    if not (root / "data/raw/cifar10/cifar-10-python.tar.gz").is_file():
        pytest.skip("Full regenerated v0.2.0 CIFAR-10 artifact is not materialized in this checkout")

    report = VRI.verify_release(
        root=root,
        dev_root=dev_root,
        heldout_root=heldout_root,
        dev_lock_path=root / "configs" / "evaluation_lock.yaml",
        heldout_lock_path=root / "configs" / "heldout_evaluation_lock.yaml",
        config_path=root / "configs" / "pilot.yaml",
        final_lock_path=root / "configs" / "final_protocol_lock.yaml",
        verify_final_lock=True,
    )
    assert report["status"] == "pass", report["failures"]
    assert report["failure_count"] == 0
    out_json, out_md = VRI.write_report(report, tmp_path / "v0.2.0_test_audit")
    assert out_json.name == "v0.2.0_test_audit.json"
    assert out_md.name == "v0.2.0_test_audit.md"
    report_text = out_json.read_text(encoding="utf-8")
    assert str(root) not in report_text
    assert ":\\" not in report_text
    assert ":/" not in report_text


def test_synthetic_clean_heldout_env_passes_with_zero_failures(tmp_path: Path) -> None:
    env = _build_synthetic_heldout_env(tmp_path, scenario="clean")
    failures, summary = VRI.audit_heldout_deep(
        root=env["root"], heldout_root=env["ho_root"], heldout_lock=env["heldout_lock"]
    )
    assert failures == []
    assert summary["receipts"] == 1


def test_detects_tampered_known_probabilities_even_with_updated_sha256(tmp_path: Path) -> None:
    env = _build_synthetic_heldout_env(tmp_path, scenario="clean")
    tampered_obs = dict(env["obs"])
    tampered_obs["known_probabilities"] = np.array(
        [[0.1, 0.9], [0.9, 0.1], [0.1, 0.9], [0.9, 0.1]], dtype=np.float32
    )
    new_sha = save_npz_with_hash(env["obs_path"], tampered_obs)
    receipt = json.loads(env["receipt_path"].read_text(encoding="utf-8"))
    receipt["provenance"]["observations_sha256"] = new_sha
    _write_json(env["receipt_path"], receipt)

    failures, _ = VRI.audit_heldout_deep(
        root=env["root"], heldout_root=env["ho_root"], heldout_lock=env["heldout_lock"]
    )
    assert any("disagrees with observations.npz" in msg for msg in failures)


def test_detects_fabricated_holm_pvalues_disagreeing_with_observations(tmp_path: Path) -> None:
    env = _build_synthetic_heldout_env(tmp_path, scenario="clean")
    receipt = json.loads(env["receipt_path"].read_text(encoding="utf-8"))
    receipt["multiplicity"]["metric_p_values"] = {"accuracy": 0.01, "ece": 0.01, "brier": 0.01}
    receipt["multiplicity"]["metric_holm_adjusted_p_values"] = {
        "accuracy": 0.03,
        "ece": 0.03,
        "brier": 0.03,
    }
    receipt["multiplicity"]["holm_adjusted_p_value"] = 0.03
    receipt["multiplicity"]["holm_reject_all"] = True
    _write_json(env["receipt_path"], receipt)

    failures, _ = VRI.audit_heldout_deep(
        root=env["root"], heldout_root=env["ho_root"], heldout_lock=env["heldout_lock"]
    )
    assert any("metric_p_values[accuracy] disagrees with recomputed" in msg for msg in failures)


def test_detects_tampered_ood_selection_manifest_with_rehashed_manifest(tmp_path: Path) -> None:
    env = _build_synthetic_heldout_env(tmp_path, scenario="ood_20")
    receipt = json.loads(env["receipt_path"].read_text(encoding="utf-8"))
    sel_path = env["root"] / receipt["stream_contract"]["ood_selection_manifest"]
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    sel["selected_indices"] = [(sel["selected_indices"][0] + 1) % 10]
    sel["manifest_sha256"] = manifest_hash(sel)
    new_file_sha = _write_json(sel_path, sel)
    receipt["stream_contract"]["ood_selection_manifest_sha256"] = new_file_sha
    _write_json(env["receipt_path"], receipt)

    failures, _ = VRI.audit_heldout_deep(
        root=env["root"], heldout_root=env["ho_root"], heldout_lock=env["heldout_lock"]
    )
    assert any("verify_ood_selection_manifest failed" in msg for msg in failures)


def test_detects_null_manifest_extra_metric_key_and_missing_acceptance_key(tmp_path: Path) -> None:
    env = _build_synthetic_heldout_env(tmp_path, scenario="clean")
    receipt = json.loads(env["receipt_path"].read_text(encoding="utf-8"))
    receipt["manifest_sha256"] = None
    receipt["stream_contract"].pop("scenario_manifest_sha256", None)
    receipt["multiplicity"]["metric_p_values"]["extra_metric"] = 0.001
    receipt["acceptance_checks"].pop("noninferiority_holm", None)
    _write_json(env["receipt_path"], receipt)

    failures, _ = VRI.audit_heldout_deep(
        root=env["root"], heldout_root=env["ho_root"], heldout_lock=env["heldout_lock"]
    )
    assert any("manifest_sha256" in msg for msg in failures)
    assert any("metric_p_values key set" in msg for msg in failures)
    assert any("acceptance_checks key set mismatch" in msg for msg in failures)


def test_detects_dev_nan_clean_delta_null_ood_auroc_and_bad_holm(tmp_path: Path) -> None:
    root = tmp_path
    eurosat_split = {
        "dataset": "eurosat",
        "label_count": 10,
        "labels_sha256": "e" * 64,
    }
    eurosat_split["manifest_sha256"] = manifest_hash(eurosat_split)
    euro_file_sha = _write_json(root / "configs" / "splits" / "eurosat_split.json", eurosat_split)

    pet_split = {
        "dataset": "oxford_iiit_pet",
        "target_count": 10,
        "target_labels_sha256": "f" * 64,
    }
    pet_split["manifest_sha256"] = manifest_hash(pet_split)
    _write_json(root / "configs" / "splits" / "oxford_iiit_pet_split.json", pet_split)

    dev_root = root / "results" / "stress_matrix" / "dev_test"
    for scenario in ("clean", "ood_05"):
        rdir = dev_root / "eurosat" / f"{scenario}_random_seed17_gated"
        rdir.mkdir(parents=True, exist_ok=True)
        probs = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
        targets = np.array([0, 1], dtype=np.int16)
        obs = {
            "dataset_item_ids": np.array([0, 1], dtype=np.int64),
            "item_source": np.zeros(2, dtype=np.int8),
            "known_targets": targets,
            "known_probabilities": probs,
            "ood_labels": np.zeros(2, dtype=np.int8),
            "action_adapt": np.zeros(2, dtype=np.int8),
            "action_updated": np.zeros(2, dtype=np.int8),
            "action_prediction_change": np.zeros(2, dtype=np.int8),
            "action_inference_adapted": np.ones(2, dtype=np.int8),
        }
        obs_sha = save_npz_with_hash(rdir / "observations.npz", obs)
        m = classification_metrics(probs.astype(np.float64), targets.astype(np.int64))
        base_m = dict(m)
        if scenario == "clean":
            m["accuracy"] = float("nan")
        rec = {
            "run_id": "dev_test",
            "dataset": "eurosat",
            "scenario": scenario,
            "stream_order": "random",
            "seed": 17,
            "method": "gated",
            "known_count": 2,
            "manifest_sha256": canonical_hash({"s": scenario}),
            "scenario_manifest_sha256": canonical_hash({"s": scenario}),
            "stream_contract": {"scenario_manifest_sha256": canonical_hash({"s": scenario})},
            "source_calibration": {
                "manifest": "configs/splits/eurosat_split.json",
                "manifest_sha256": euro_file_sha,
                "target_overlap_count": 0,
            },
            "base_known_metrics": base_m,
            "metrics": {
                **m,
                "accepted_known_count": 0,
                "accepted_ood_count": 0,
                "updated_known_count": 0,
                "updated_ood_count": 0,
                "known_prediction_change_rate": 0.0,
                "ood_prediction_change_rate": 0.0,
                "known_inference_adapted_count": 2,
                "ood_inference_adapted_count": 0,
                "ood_cache_occupancy": 0,
                "final_prototype_drift": 0.0,
            },
            "provenance": {
                "lock_sha256": "1" * 64,
                "config_sha256": "2" * 64,
                "code_sha256": "3" * 64,
                "git_revision": "deadbeef",
                "git_dirty": False,
                "config_path": "configs/pilot.yaml",
                "observations_file": "observations.npz",
                "observations_sha256": obs_sha,
            },
        }
        if scenario == "ood_05":
            rec["ood_auroc"] = None
            rec["ood_fpr95"] = 0.05
        _write_json(rdir / "receipt.json", rec)

    # Create paired_intervals with 120 rows where one family has mismatched Holm p-value
    pi_rows = []
    for idx in range(32):
        for metric in ("known_accuracy", "known_ece", "known_brier"):
            pi_rows.append(
                {
                    "dataset": "eurosat",
                    "scenario": f"s{idx}",
                    "stream_order": "random",
                    "metric": metric,
                    "comparison": "tda_minus_gated",
                    "mean_difference": 0.01,
                    "ci_lower": 0.0,
                    "ci_upper": 0.02,
                    "p_value": 0.01,
                    "holm_adjusted_p_value": 0.99 if idx == 0 and metric == "known_accuracy" else 0.03,
                    "holm_reject": True,
                    "bootstrap_method": "paired_hierarchical_bootstrap",
                    "estimand": "fixed_trajectory_item_resampling",
                    "block_unit": "dataset_scenario_order_seed",
                    "within_block_unit": "known_target_item",
                    "within_block_resamples": 64,
                }
            )
    for idx in range(24):
        pi_rows.append(
            {
                "dataset": "eurosat",
                "scenario": f"ood_{idx}",
                "stream_order": "random",
                "metric": "ood_auroc",
                "comparison": "shared_seed_mean",
                "mean_difference": 0.95,
                "ci_lower": 0.9,
                "ci_upper": 1.0,
                "p_value": None,
                "holm_adjusted_p_value": None,
                "holm_reject": None,
                "bootstrap_method": "paired_hierarchical_bootstrap",
                "estimand": "shared_detector_item_resampling",
                "block_unit": "dataset_scenario_order_seed",
                "within_block_unit": "evaluation_item",
                "within_block_resamples": 64,
            }
        )
    _write_json(dev_root / "paired_intervals.json", pi_rows)
    pd.DataFrame(pi_rows).to_csv(dev_root / "paired_intervals.csv", index=False)

    dev_lock = {
        "datasets": ["eurosat"],
        "stream_orders": ["random"],
        "seeds": [17],
        "methods": ["gated"],
        "stress_streams": {
            "corruptions": [],
            "corruption_severity": 3,
            "ood_contamination_levels": [0.05],
        },
        "confidence_intervals": {
            "method": "paired_hierarchical_bootstrap",
            "estimand": "fixed_trajectory_item_resampling",
            "block_unit": "dataset_scenario_order_seed",
            "within_block_unit": "known_target_item",
            "within_block_resamples": 64,
        },
        "multiplicity": {"method": "holm", "alpha": 0.05},
        "acceptance": {
            "metrics": {
                "accuracy": {"direction": "maximize", "margin": 0.01},
                "ece": {"direction": "minimize", "margin": 0.02},
                "brier": {"direction": "minimize", "margin": 0.02},
            }
        },
        "provenance": {"lock_sha256": "1" * 64, "config_sha256": "2" * 64, "code_sha256": "3" * 64},
    }

    failures, _ = VRI.audit_dev_deep(root=root, dev_root=dev_root, dev_lock=dev_lock)
    assert any("non-finite clean accuracy" in msg for msg in failures)
    assert any("ood_auroc missing, non-finite, or outside [0, 1]" in msg for msg in failures)
    assert any("holm_adjusted_p_value mismatch" in msg for msg in failures)


def test_dotted_output_stem_resolves_without_truncation(tmp_path: Path) -> None:
    stem = tmp_path / "v0.2.0_deep_integrity_audit"
    json_path, md_path = VRI.resolve_output_paths(stem)
    assert json_path == tmp_path / "v0.2.0_deep_integrity_audit.json"
    assert md_path == tmp_path / "v0.2.0_deep_integrity_audit.md"

    json_from_json, md_from_json = VRI.resolve_output_paths(
        tmp_path / "v0.2.0_deep_integrity_audit.json"
    )
    assert json_from_json == json_path
    assert md_from_json == md_path

    json_from_md, md_from_md = VRI.resolve_output_paths(
        tmp_path / "v0.2.0_deep_integrity_audit.md"
    )
    assert json_from_md == json_path
    assert md_from_md == md_path


def test_summary_receipt_parity_checks_json_and_csv_rows(tmp_path: Path) -> None:
    record = {
        "run_id": "run1",
        "dataset": "eurosat",
        "scenario": "clean",
        "stream_order": "random",
        "seed": 17,
        "method": "gated",
        "scenario_manifest_sha256": "a" * 64,
        "metrics": {"accuracy": 0.5, "samples": 4},
    }
    key = ("eurosat", "clean", "random", 17, "gated")
    records = {key: record}
    row = {
        "run_id": "run1",
        "dataset": "eurosat",
        "scenario": "clean",
        "stream_order": "random",
        "seed": 17,
        "method": "gated",
        "scenario_manifest_sha256": "a" * 64,
        "accuracy": 0.5,
        "samples": 4,
    }
    json_path = tmp_path / "summary.json"
    _write_json(json_path, [row])
    csv_path = tmp_path / "summary.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    schema = set(row)
    assert VRI._summary_receipt_parity(
        json_path, records, label="json", expected_fields=schema
    ) == []
    assert VRI._summary_receipt_parity(
        csv_path, records, label="csv", expected_fields=schema
    ) == []

    truncated = {key: value for key, value in row.items() if key != "accuracy"}
    _write_json(json_path, [truncated])
    failures = VRI._summary_receipt_parity(
        json_path, records, label="json", expected_fields=schema
    )
    assert any("fields differ" in failure for failure in failures)

    row["unexpected_field"] = 1
    _write_json(json_path, [row])
    failures = VRI._summary_receipt_parity(
        json_path, records, label="json", expected_fields=schema
    )
    assert any("fields differ" in failure for failure in failures)

    row.pop("unexpected_field")
    row["accuracy"] = 0.6
    _write_json(json_path, [row])
    failures = VRI._summary_receipt_parity(json_path, records, label="json")
    assert any("accuracy" in failure for failure in failures)

    row["accuracy"] = 0.5
    row["holm_reject_all"] = False
    record["multiplicity"] = {"holm_reject_all": True}
    _write_json(json_path, [row])
    failures = VRI._summary_receipt_parity(json_path, records, label="json")
    assert any("holm_reject_all" in failure for failure in failures)


def test_recompute_ood_metrics_uses_observation_scores_and_labels() -> None:
    auroc, fpr95 = VRI._recompute_ood_metrics(
        {
            "ood_scores": np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32),
            "ood_labels": np.array([0, 1, 0, 1], dtype=np.int8),
        }
    )
    assert auroc is not None and np.isclose(auroc, 0.75)
    assert fpr95 is not None and np.isclose(fpr95, 0.5)


def test_recompute_ood_metrics_rejects_mismatched_observation_shapes() -> None:
    with pytest.raises(ValueError, match="equally sized"):
        VRI._recompute_ood_metrics(
            {
                "ood_scores": np.array([0.1, 0.2], dtype=np.float32),
                "ood_labels": np.array([0], dtype=np.int8),
            }
        )
