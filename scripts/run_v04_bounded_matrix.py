"""Run the bounded v0.4 CIFAR-100 development matrix.

This runner is intentionally development-only. It verifies the prepared v0.4
lock, uses the immutable CIFAR-100 split, calibrates the gate from known
source examples only, and records deterministic OOD selection manifests for
each stream seed and contamination level. It never opens a held-out lock.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rctta.config import load_config
from rctta.corruptions import CORRUPTIONS
from rctta.datasets import CorruptedDataset
from rctta.evaluate import encode_probabilities
from rctta.metrics import classification_metrics
from rctta.model import FrozenCLIP
from rctta.provenance import (
    canonical_hash,
    file_sha256,
    loaded_yaml,
    receipt_provenance,
)
from rctta.splits import load_split_manifest
from rctta.stream_eval import calibrate_gate, embedding_ood_scores, evaluate_gated_stream
from rctta.streams import make_stream_indices
from rctta.v03_datasets import load_v03_dataset
from rctta.v04_ood import verify_ood_manifest
from rctta.v04_protocol import verify_v04_protocol_lock

DEFAULT_SEEDS = (17, 23)
DEFAULT_ORDERS = ("random", "class_blocks", "dirichlet")
KNOWN_DATASET = "cifar100"
OOD_SOURCES = ("eurosat", "oxford_iiit_pet", "cifar10")
CONTAMINATION_LEVELS = (0.05, 0.10, 0.20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/v0.4.0_bounded.yaml"))
    parser.add_argument(
        "--protocol-lock", type=Path, default=Path("configs/v0.4.0_protocol_lock.yaml")
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--orders", nargs="+", choices=DEFAULT_ORDERS, default=list(DEFAULT_ORDERS))
    parser.add_argument("--target-limit", type=int)
    parser.add_argument("--ood-limit", type=int)
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, default=Path("results/dev_matrix/v0.4_bounded_cifar100")
    )
    return parser.parse_args()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _selection_indices(source_count: int, known_count: int, level: float, seed: int, limit: int) -> np.ndarray:
    if not 0.0 < level < 1.0:
        raise ValueError(f"contamination level must be between zero and one: {level}")
    required = math.ceil(level / (1.0 - level) * known_count)
    if required > limit:
        raise ValueError(
            f"ood-limit {limit} is too small for level {level:.2f} and {known_count} known items"
        )
    if required > source_count:
        raise ValueError(
            f"OOD source has {source_count} items but {required} are required at level {level:.2f}"
        )
    selection_seed = int(seed * 1000 + round(level * 100))
    rng = np.random.default_rng(selection_seed)
    return np.asarray(rng.permutation(source_count)[:required], dtype=np.int64)


def _selection_manifest(
    *,
    source_manifest: dict[str, Any],
    source_name: str,
    known_count: int,
    level: float,
    seed: int,
    indices: np.ndarray,
) -> dict[str, Any]:
    source_entry = next(entry for entry in source_manifest["sources"] if entry["dataset"] == source_name)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "protocol_cycle": "v0.4.0",
        "target_dataset": KNOWN_DATASET,
        "source_dataset": source_name,
        "source_count": int(source_entry["source_count"]),
        "source_labels_sha256": source_entry["source_labels_sha256"],
        "known_count": int(known_count),
        "contamination_level": float(level),
        "stream_seed": int(seed),
        "selection_seed": int(seed * 1000 + round(level * 100)),
        "selection_method": "numpy.default_rng(selection_seed).permutation(source_count)[:ceil(level/(1-level)*known_count)]",
        "selected_indices": indices.astype(np.int64).tolist(),
    }
    payload["manifest_sha256"] = canonical_hash(payload)
    return payload


def _action_summary(decisions: list[dict[str, Any]], known_mask: np.ndarray) -> dict[str, Any]:
    known_mask = np.asarray(known_mask, dtype=bool)
    ood_mask = ~known_mask
    adapted = np.asarray([bool(item["adapt"]) for item in decisions], dtype=bool)
    updated = np.asarray([bool(item["updated"]) for item in decisions], dtype=bool)
    changed = np.asarray([bool(item["prediction_change"]) for item in decisions], dtype=bool)
    predicted = np.asarray([int(item["predicted_class"]) for item in decisions], dtype=np.int64)
    update_classes, update_counts = np.unique(predicted[updated], return_counts=True)
    del update_classes

    def count(values: np.ndarray, mask: np.ndarray) -> int:
        return int((values & mask).sum())

    def rate(values: np.ndarray, mask: np.ndarray) -> float:
        return float(values[mask].mean()) if mask.any() else 0.0

    return {
        "total_count": len(decisions),
        "known_count": int(known_mask.sum()),
        "ood_count": int(ood_mask.sum()),
        "accepted_known_count": count(adapted, known_mask),
        "accepted_ood_count": count(adapted, ood_mask),
        "updated_known_count": count(updated, known_mask),
        "updated_ood_count": count(updated, ood_mask),
        "prediction_change_known_count": count(changed, known_mask),
        "prediction_change_ood_count": count(changed, ood_mask),
        "known_adaptation_rate": rate(adapted, known_mask),
        "ood_adaptation_rate": rate(adapted, ood_mask),
        "known_update_rate": rate(updated, known_mask),
        "ood_update_rate": rate(updated, ood_mask),
        "known_prediction_change_rate": rate(changed, known_mask),
        "ood_prediction_change_rate": rate(changed, ood_mask),
        "updated_class_count": len(update_counts),
        "max_updates_one_class": int(update_counts.max()) if len(update_counts) else 0,
        "ood_cache_occupancy": 0,
    }


def _load_contract(root: Path, config_path: Path, lock_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config_path = config_path if config_path.is_absolute() else root / config_path
    lock_path = lock_path if lock_path.is_absolute() else root / lock_path
    config = load_config(config_path)
    lock = loaded_yaml(lock_path)
    verify_v04_protocol_lock(lock, root=root, lock_path=lock_path)
    if lock.get("evaluation_phase") != "development" or lock.get("development", {}).get("heldout_evaluation_allowed"):
        raise ValueError("v0.4 bounded runner requires the held-out evaluation gate to remain closed")
    if config_path.resolve() != (root / lock["provenance"]["config_path"]).resolve():
        raise ValueError("bounded config does not match the v0.4 protocol lock")
    source_manifest_path = root / lock["development"]["ood_pool_manifests"][0]
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    verify_ood_manifest(
        source_manifest_path,
        root=root,
        prompt_mapping_sha256=lock["prompt_mapping"]["sha256"],
        verify_sources=True,
    )
    return config, lock, source_manifest


def _encode_with_known_text(
    clip: FrozenCLIP,
    dataset: Any,
    indices: np.ndarray,
    text_features: Any,
    *,
    batch_size: int,
    num_workers: int,
) -> dict[str, np.ndarray]:
    return encode_probabilities(
        clip,
        dataset,
        np.asarray(indices, dtype=np.int64),
        text_features,
        batch_size=batch_size,
        num_workers=num_workers,
        compute_agreement=True,
    )


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1].resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock_path = args.protocol_lock if args.protocol_lock.is_absolute() else root / args.protocol_lock
    config, lock, source_manifest = _load_contract(root, config_path, lock_path)
    output = args.output if args.output.is_absolute() else root / args.output
    output.mkdir(parents=True, exist_ok=True)
    receipt_dir = output / "receipts"
    selection_dir = output / "selection_manifests"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    selection_dir.mkdir(parents=True, exist_ok=True)

    known_root = root / config["project"]["data_root"]
    split_path = root / "configs" / "splits" / "cifar100_split.json"
    known_info: Any | None = None
    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir=root / ".cache" / "open_clip",
    )
    known_info = load_v03_dataset(KNOWN_DATASET, known_root, clip.preprocess, download=False)
    calibration_indices, target_indices, _, split_hash = load_split_manifest(
        split_path,
        dataset=KNOWN_DATASET,
        labels=known_info.labels,
        split_seed=int(config["datasets"]["split_seed"]),
        calibration_fraction=float(config["datasets"]["calibration_fraction"]),
        target_fraction=float(config["datasets"]["target_fraction"]),
    )
    target_limit = int(args.target_limit or config["evaluation"]["target_limit"])
    ood_limit = int(args.ood_limit or config["evaluation"]["ood_limit"])
    scenario_names = tuple(args.scenarios or config["evaluation"].get("scenarios", ["clean"]))
    if not scenario_names:
        raise ValueError("at least one development scenario is required")
    for scenario_name in scenario_names:
        if scenario_name == "clean":
            continue
        try:
            corruption_name, severity_text = scenario_name.rsplit("_s", 1)
            severity = int(severity_text)
        except ValueError as error:
            raise ValueError(f"invalid corruption scenario {scenario_name}") from error
        if corruption_name not in CORRUPTIONS or severity not in range(1, 6):
            raise ValueError(f"unsupported corruption scenario {scenario_name}")
    if target_limit <= 0 or target_limit > len(target_indices):
        raise ValueError("target-limit must be within the locked target split")
    fixed_target_indices = target_indices[:target_limit]
    known_labels_all = np.asarray(known_info.labels, dtype=np.int64)
    target_labels = known_labels_all[fixed_target_indices]

    print(f"encoding CIFAR-100 calibration pool ({len(calibration_indices)} images)", flush=True)
    text_features_tensor = clip.encode_text(known_info.class_names)
    text_features = text_features_tensor.detach().float().cpu().numpy()
    calibration = _encode_with_known_text(
        clip,
        known_info.dataset,
        calibration_indices,
        text_features_tensor,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    calibrated = calibrate_gate(
        calibration["features"],
        calibration["probabilities"],
        calibration["targets"],
        shift_quantile=float(config["adaptation"]["shift_quantile"]),
        confidence_quantile=float(config["adaptation"]["confidence_quantile"]),
        agreement_threshold=float(config["adaptation"]["agreement_threshold"]),
        ood_quantile=float(config["adaptation"]["ood_quantile"]),
        min_pseudolabel_precision=float(config["adaptation"]["min_pseudolabel_precision"]),
        known_ood_scores=embedding_ood_scores(calibration["features"], text_features),
    )
    print(f"encoding CIFAR-100 target pool ({len(fixed_target_indices)} images)", flush=True)
    known_target = _encode_with_known_text(
        clip,
        known_info.dataset,
        fixed_target_indices,
        text_features_tensor,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    raw_target_info = load_v03_dataset(KNOWN_DATASET, known_root, None, download=False)

    source_infos: dict[str, Any] = {}
    source_union_indices: dict[str, np.ndarray] = {}
    selection_records: dict[tuple[str, int, float], dict[str, Any]] = {}
    for source_name in OOD_SOURCES:
        source_split = "test" if source_name == "oxford_iiit_pet" else None
        source_infos[source_name] = load_v03_dataset(
            source_name, known_root, clip.preprocess, source_split, download=False
        )
        union: set[int] = set()
        for seed in args.seeds:
            for level in CONTAMINATION_LEVELS:
                selected = _selection_indices(
                    len(source_infos[source_name].labels),
                    len(fixed_target_indices),
                    level,
                    seed,
                    ood_limit,
                )
                manifest = _selection_manifest(
                    source_manifest=source_manifest,
                    source_name=source_name,
                    known_count=len(fixed_target_indices),
                    level=level,
                    seed=seed,
                    indices=selected,
                )
                path = selection_dir / f"{source_name}__ood_{int(level * 100):02d}__seed{seed}.json"
                _write_json(path, manifest)
                selection_records[(source_name, seed, level)] = {
                    "path": path.relative_to(output).as_posix(),
                    "sha256": file_sha256(path),
                    "manifest_sha256": manifest["manifest_sha256"],
                    "indices": selected,
                }
                union.update(int(index) for index in selected)
        source_union_indices[source_name] = np.asarray(sorted(union), dtype=np.int64)

    source_encoded: dict[str, dict[str, np.ndarray]] = {}
    source_position: dict[str, dict[int, int]] = {}
    for source_name in OOD_SOURCES:
        indices = source_union_indices[source_name]
        print(f"encoding {source_name} OOD pool ({len(indices)} selected images)", flush=True)
        source_encoded[source_name] = _encode_with_known_text(
            clip,
            source_infos[source_name].dataset,
            indices,
            text_features_tensor,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        source_position[source_name] = {int(index): position for position, index in enumerate(indices)}

    provenance = receipt_provenance(lock=lock, root=root, config_path=config_path)
    config_file_sha = file_sha256(config_path)
    records: list[dict[str, Any]] = []
    for seed in args.seeds:
        scenario_encoded: dict[str, dict[str, np.ndarray]] = {"clean": known_target}
        for scenario_name in scenario_names:
            if scenario_name == "clean":
                continue
            corruption_name, severity_text = scenario_name.rsplit("_s", 1)
            print(f"encoding CIFAR-100 {scenario_name} target pool seed={seed}", flush=True)
            corrupted = CorruptedDataset(
                raw_target_info.dataset,
                clip.preprocess,
                corruption_name,
                int(severity_text),
                seed,
            )
            scenario_encoded[scenario_name] = _encode_with_known_text(
                clip,
                corrupted,
                fixed_target_indices,
                text_features_tensor,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
        for order in args.orders:
            for scenario in scenario_names:
                known = scenario_encoded[scenario]
                contamination_cases = [(None, None)] + [
                    (source, contamination)
                    for source in OOD_SOURCES
                    for contamination in CONTAMINATION_LEVELS
                ]
                for source_name, level in contamination_cases:
                    known_count = len(fixed_target_indices)
                    probabilities = known["probabilities"]
                    features = known["features"]
                    agreements = known["agreements"]
                    labels = target_labels.copy()
                    item_ids = [f"cifar100:{int(index)}" for index in fixed_target_indices]
                    selection_ref: dict[str, Any] | None = None
                    if source_name is not None and level is not None:
                        selection_ref = selection_records[(source_name, seed, level)]
                        selected_indices = selection_ref["indices"]
                        positions = np.asarray(
                            [source_position[source_name][int(index)] for index in selected_indices],
                            dtype=np.int64,
                        )
                        ood_encoded = source_encoded[source_name]
                        probabilities = np.concatenate(
                            [probabilities, ood_encoded["probabilities"][positions]]
                        )
                        features = np.concatenate([features, ood_encoded["features"][positions]])
                        agreements = np.concatenate(
                            [agreements, ood_encoded["agreements"][positions]]
                        )
                        labels = np.concatenate(
                            [labels, np.full(len(selected_indices), -1, dtype=np.int64)]
                        )
                        item_ids.extend(f"{source_name}:{int(index)}" for index in selected_indices)
                    stream_indices = make_stream_indices(
                        labels,
                        order=order,
                        seed=seed,
                        dirichlet_alpha=float(config["stream"]["dirichlet_alpha"]),
                        dirichlet_num_slots=int(config["stream"]["dirichlet_num_slots"]),
                        ood_interleave=str(config["stream"]["ood_interleave"]),
                    )
                    ordered_features = features[stream_indices]
                    ordered_probabilities = probabilities[stream_indices]
                    ordered_labels = labels[stream_indices]
                    ordered_agreements = agreements[stream_indices]
                    ordered_item_ids = [item_ids[int(index)] for index in stream_indices]
                    known_mask = ordered_labels >= 0
                    frozen_metrics = classification_metrics(
                        ordered_probabilities[known_mask], ordered_labels[known_mask]
                    )
                    gated = evaluate_gated_stream(
                        features=ordered_features,
                        base_probabilities=ordered_probabilities,
                        targets=ordered_labels,
                        text_features=text_features,
                        logit_scale=float(clip.logit_scale.item()),
                        calibrated=calibrated,
                        ema_rate=float(config["adaptation"]["ema_rate"]),
                        anchor_cosine_floor=float(config["adaptation"]["anchor_cosine_floor"]),
                        max_updates_per_class=int(config["adaptation"]["max_updates_per_class"]),
                        visual_residual_scale=float(config["adaptation"]["visual_residual_scale"]),
                        max_logit_delta=float(config["adaptation"]["max_logit_delta"]),
                        agreements=ordered_agreements,
                        ood_scores=embedding_ood_scores(ordered_features, text_features),
                        enable_updates=True,
                        metric_mask=known_mask,
                    )
                    action = _action_summary(gated["decisions"], known_mask)
                    contamination = "clean" if level is None else f"ood_{int(level * 100):02d}"
                    common: dict[str, Any] = {
                        "schema_version": 1,
                        "evaluation_phase": "development",
                        "protocol_cycle": "v0.4.0",
                        "dataset": KNOWN_DATASET,
                        "method": "frozen",
                        "scenario": scenario,
                        "contamination": contamination,
                        "ood_source": source_name,
                        "stream_order": order,
                        "seed": int(seed),
                        "known_count": int(known_count),
                        "ood_count": int((~known_mask).sum()),
                        "stream_item_ids": ordered_item_ids,
                        "split_manifest": {
                            "path": "configs/splits/cifar100_split.json",
                            "sha256": split_hash,
                            "target_selection": "first target indices from the locked sorted target partition",
                        },
                        "stream_contract": {
                            "dirichlet_alpha": float(config["stream"]["dirichlet_alpha"]),
                            "dirichlet_num_slots": int(config["stream"]["dirichlet_num_slots"]),
                            "ood_interleave": str(config["stream"]["ood_interleave"]),
                        },
                        "selection_manifest": None
                        if selection_ref is None
                        else {
                            "path": selection_ref["path"],
                            "sha256": selection_ref["sha256"],
                            "manifest_sha256": selection_ref["manifest_sha256"],
                        },
                        "provenance": {**provenance, "config_file_sha256": config_file_sha},
                    }
                    frozen = {
                        **common,
                        "method": "frozen",
                        "metrics": frozen_metrics,
                        "actions": {
                            "total_count": len(ordered_labels),
                            "known_count": int(known_mask.sum()),
                            "ood_count": int((~known_mask).sum()),
                        },
                    }
                    gated_record = {
                        **common,
                        "method": "gated",
                        "metrics": gated["metrics"],
                        "actions": action,
                        "calibration": {
                            "shift_threshold": calibrated.shift_threshold,
                            "confidence_threshold": calibrated.confidence_threshold,
                            "agreement_threshold": calibrated.agreement_threshold,
                            "ood_threshold": calibrated.ood_threshold,
                            "source_calibration_count": len(calibration_indices),
                            "source_ood_score_policy": "known CIFAR-100 calibration embeddings only",
                        },
                    }
                    for record in (frozen, gated_record):
                        records.append(record)
                        receipt_path = receipt_dir / (
                            f"{record['method']}__{scenario}__{order}__seed{seed}__"
                            f"{contamination}{'' if source_name is None else f'__{source_name}'}.json"
                        )
                        _write_json(receipt_path, record)
                    print(
                        f"completed {scenario} {contamination} {source_name or 'none'} {order} seed={seed}",
                        flush=True,
                    )

    summary_fields = [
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
    ]
    rows: list[dict[str, Any]] = []
    for record in records:
        metrics = record["metrics"]
        actions = record["actions"]
        rows.append(
            {
                "method": record["method"],
                "scenario": record["scenario"],
                "contamination": record["contamination"],
                "ood_source": record["ood_source"] or "",
                "stream_order": record["stream_order"],
                "seed": record["seed"],
                "known_count": record["known_count"],
                "ood_count": record["ood_count"],
                "accuracy": metrics.get("accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "ece": metrics.get("ece"),
                "brier": metrics.get("brier"),
                "updated_ood_count": actions.get("updated_ood_count", 0),
                "accepted_ood_count": actions.get("accepted_ood_count", 0),
                "rejected_known_count": actions.get("rejected_known_count", 0),
                "rejected_ood_count": actions.get("rejected_ood_count", 0),
                "known_prediction_change_rate": actions.get("known_prediction_change_rate", 0.0),
                "ood_prediction_change_rate": actions.get("ood_prediction_change_rate", 0.0),
                "ood_cache_occupancy": actions.get("ood_cache_occupancy", 0),
                "final_prototype_drift": metrics.get("final_prototype_drift", 0.0),
            }
        )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(rows)
    _write_json(output / "summary.json", records)
    manifest = {
        "schema_version": 1,
        "status": "pass",
        "evaluation_phase": "development",
        "protocol_lock_sha256": lock["provenance"]["lock_sha256"],
        "config_path": config_path.relative_to(root).as_posix(),
        "config_sha256": provenance["config_sha256"],
        "config_file_sha256": config_file_sha,
        "split_manifest_sha256": split_hash,
        "known_dataset": KNOWN_DATASET,
        "scenarios": list(scenario_names),
        "ood_sources": list(OOD_SOURCES),
        "contamination_levels": ["clean", "ood_05", "ood_10", "ood_20"],
        "seeds": [int(seed) for seed in args.seeds],
        "orders": list(args.orders),
        "target_limit": target_limit,
        "ood_limit": ood_limit,
        "receipt_count": len(records),
        "receipt_digest": canonical_hash(records),
        "safety": {
            "max_updated_ood_count": max(int(record["actions"].get("updated_ood_count", 0)) for record in records),
            "max_accepted_ood_count": max(int(record["actions"].get("accepted_ood_count", 0)) for record in records),
            "max_ood_cache_occupancy": max(int(record["actions"].get("ood_cache_occupancy", 0)) for record in records),
            "max_gated_prototype_drift": max(
                float(record["metrics"].get("final_prototype_drift", 0.0))
                for record in records
                if record["method"] == "gated"
            ),
        },
    }
    _write_json(output / "run_manifest.json", manifest)
    print(f"Wrote {len(records)} development receipts to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

