"""Run the locked v0.4 CIFAR-100 held-out gated evaluation.

The command is fail-closed. With the prepared lock it supports ``--dry-run``
for provenance inspection, while image evaluation requires a lock explicitly
marked ``status: locked`` and ``evaluation_allowed: true``.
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
from rctta.provenance import canonical_hash, file_sha256, loaded_yaml, receipt_provenance
from rctta.splits import load_split_manifest
from rctta.stream_eval import calibrate_gate, embedding_ood_scores, evaluate_gated_stream
from rctta.streams import make_stream_indices
from rctta.v03_datasets import load_v03_dataset
from rctta.v04_heldout import heldout_lock_hash, verify_v04_heldout_lock

OOD_SOURCES = ("eurosat", "oxford_iiit_pet", "cifar10")
CONTAMINATION_LEVELS = (0.05, 0.10, 0.20)
TARGET_SCENARIOS = ("clean", "blur_s5", "noise_s5", "jpeg_s5", "low_light_s5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/v0.4.0_heldout.yaml"))
    parser.add_argument("--lock", type=Path, default=Path("configs/v0.4.0_heldout_lock.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _encode(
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


def _heldout_selection_indices(
    source_count: int,
    known_count: int,
    level: float,
    seed: int,
    offset: int,
    development_reserved: set[int],
) -> np.ndarray:
    required = math.ceil(level / (1.0 - level) * known_count)
    candidates = np.asarray(
        sorted(set(range(source_count)).difference(development_reserved)), dtype=np.int64
    )
    if required > len(candidates):
        raise ValueError(
            f"held-out OOD source has {len(candidates)} unreserved items but {required} are required"
        )
    selection_seed = int(seed * 1000 + round(level * 100) + offset)
    rng = np.random.default_rng(selection_seed)
    return candidates[rng.permutation(len(candidates))[:required]]


def _development_reserved_indices(source_count: int, known_count: int) -> set[int]:
    reserved: set[int] = set()
    for seed in (17, 23, 29, 31, 37):
        for level in CONTAMINATION_LEVELS:
            count = math.ceil(level / (1.0 - level) * known_count)
            selection_seed = int(seed * 1000 + round(level * 100))
            rng = np.random.default_rng(selection_seed)
            reserved.update(int(index) for index in rng.permutation(source_count)[:count])
    return reserved


def _selection_manifest(
    source_name: str,
    source_count: int,
    source_labels_sha256: str,
    known_count: int,
    level: float,
    seed: int,
    offset: int,
    development_reserved_count: int,
    indices: np.ndarray,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "protocol_cycle": "v0.4.0",
        "evaluation_phase": "held_out",
        "target_dataset": "cifar100",
        "source_dataset": source_name,
        "source_count": int(source_count),
        "source_labels_sha256": source_labels_sha256,
        "known_count": int(known_count),
        "contamination_level": float(level),
        "stream_seed": int(seed),
        "selection_seed": int(seed * 1000 + round(level * 100) + offset),
        "selection_seed_offset": int(offset),
        "development_reserved_count": int(development_reserved_count),
        "selected_indices": np.asarray(indices, dtype=np.int64).tolist(),
    }
    payload["manifest_sha256"] = canonical_hash(payload)
    return payload


def _load_contract(
    root: Path,
    config_path: Path,
    lock_path: Path,
    dry_run: bool,
    preflight: bool = False,
) -> tuple[dict, dict]:
    if dry_run and preflight:
        raise ValueError("--dry-run and --preflight cannot be combined")
    config_path = config_path if config_path.is_absolute() else root / config_path
    lock_path = lock_path if lock_path.is_absolute() else root / lock_path
    config = load_config(config_path)
    lock = loaded_yaml(lock_path)
    verify_v04_heldout_lock(
        lock,
        root=root,
        lock_path=lock_path,
        require_locked=not dry_run and not preflight,
        verify_external_inputs=not dry_run,
    )
    if config_path.resolve() != (root / lock["provenance"]["config_path"]).resolve():
        raise ValueError("held-out config does not match the v0.4 held-out lock")
    return config, lock


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1].resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    config, lock = _load_contract(root, config_path, lock_path, args.dry_run, args.preflight)
    lock_hash = heldout_lock_hash(lock)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "CLOSED" if lock["status"] != "locked" else "READY",
                    "evaluation_allowed": lock["heldout"]["evaluation_allowed"],
                    "lock_sha256": lock_hash,
                    "target_count": lock["heldout"]["target_count"],
                },
                sort_keys=True,
            )
        )
        return 0
    if args.preflight:
        expected_receipts = (
            len(lock["datasets"])
            * len(lock["seeds"])
            * len(lock["stream_orders"])
            * len(TARGET_SCENARIOS)
            * (1 + len(OOD_SOURCES) * len(CONTAMINATION_LEVELS))
            * 2
        )
        expected_selection_manifests = len(lock["seeds"]) * len(OOD_SOURCES) * len(CONTAMINATION_LEVELS)
        print(
            json.dumps(
                {
                    "status": "READY_TO_OPEN"
                    if lock["status"] == "prepared" and lock["heldout"]["evaluation_allowed"] is False
                    else "OPEN_LOCK_VERIFIED",
                    "evaluation_allowed": lock["heldout"]["evaluation_allowed"],
                    "external_inputs_verified": True,
                    "lock_sha256": lock_hash,
                    "target_count": lock["heldout"]["target_count"],
                    "expected_receipts": expected_receipts,
                    "expected_selection_manifests": expected_selection_manifests,
                },
                sort_keys=True,
            )
        )
        return 0

    output = args.output or Path("results/heldout_matrix") / f"v0.4.0_{lock_hash[:12]}"
    output = output if output.is_absolute() else root / output
    if output.exists():
        raise FileExistsError(f"refusing to overwrite held-out output: {output}")
    receipt_dir = output / "receipts"
    selection_dir = output / "selection_manifests"
    receipt_dir.mkdir(parents=True, exist_ok=False)
    selection_dir.mkdir(parents=True, exist_ok=False)

    data_root = root / config["project"]["data_root"]
    known_info = load_v03_dataset("cifar100", data_root, None, download=False)
    base_split_path = root / "configs/splits/cifar100_split.json"
    heldout_split_path = root / lock["heldout"]["source_split_manifest"]
    base_calibration, _, _, base_split_hash = load_split_manifest(
        base_split_path,
        dataset="cifar100",
        labels=known_info.labels,
        split_seed=int(config["datasets"]["split_seed"]),
        calibration_fraction=float(config["datasets"]["calibration_fraction"]),
        target_fraction=float(config["datasets"]["target_fraction"]),
    )
    heldout_manifest = json.loads(heldout_split_path.read_text(encoding="utf-8"))
    target_indices = np.asarray(heldout_manifest["heldout_indices"], dtype=np.int64)
    if len(target_indices) != int(lock["heldout"]["target_count"]):
        raise ValueError("held-out target count does not match the lock")
    target_labels_all = np.asarray(known_info.labels, dtype=np.int64)
    target_labels = target_labels_all[target_indices]

    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir=root / ".cache" / "open_clip",
    )
    text_features_tensor = clip.encode_text(known_info.class_names)
    text_features = text_features_tensor.detach().float().cpu().numpy()
    calibration = _encode(
        clip,
        known_info.dataset,
        base_calibration,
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
    known_info = load_v03_dataset("cifar100", data_root, clip.preprocess, download=False)
    known_clean = _encode(
        clip,
        known_info.dataset,
        target_indices,
        text_features_tensor,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    raw_target = load_v03_dataset("cifar100", data_root, None, download=False)

    source_manifest_path = root / lock["heldout"]["ood_pool_manifests"][0]
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    offset = int(config["heldout"]["ood_selection_seed_offset"])
    development_known_count = int(config["heldout"]["development_reservation_known_count"])
    source_infos: dict[str, Any] = {}
    source_indices: dict[str, set[int]] = {}
    selections: dict[tuple[str, int, float], dict[str, Any]] = {}
    for source_name in OOD_SOURCES:
        source_split = "test" if source_name == "oxford_iiit_pet" else None
        source_infos[source_name] = load_v03_dataset(
            source_name, data_root, clip.preprocess, source_split, download=False
        )
        source_entry = next(item for item in source_manifest["sources"] if item["dataset"] == source_name)
        source_indices[source_name] = set()
        development_reserved = _development_reserved_indices(
            len(source_infos[source_name].labels), development_known_count
        )
        for seed in lock["seeds"]:
            for level in CONTAMINATION_LEVELS:
                selected = _heldout_selection_indices(
                    len(source_infos[source_name].labels),
                    len(target_indices),
                    level,
                    int(seed),
                    offset,
                    development_reserved,
                )
                manifest = _selection_manifest(
                    source_name,
                    len(source_infos[source_name].labels),
                    source_entry["source_labels_sha256"],
                    len(target_indices),
                    level,
                    int(seed),
                    offset,
                    len(development_reserved),
                    selected,
                )
                path = selection_dir / f"{source_name}__ood_{int(level * 100):02d}__seed{seed}.json"
                _write_json(path, manifest)
                selections[(source_name, int(seed), level)] = {
                    "indices": selected,
                    "path": path.relative_to(output).as_posix(),
                    "sha256": file_sha256(path),
                    "manifest_sha256": manifest["manifest_sha256"],
                }
                source_indices[source_name].update(int(index) for index in selected)

    encoded_sources: dict[str, dict[str, np.ndarray]] = {}
    source_positions: dict[str, dict[int, int]] = {}
    for source_name in OOD_SOURCES:
        indices = np.asarray(sorted(source_indices[source_name]), dtype=np.int64)
        encoded_sources[source_name] = _encode(
            clip,
            source_infos[source_name].dataset,
            indices,
            text_features_tensor,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        source_positions[source_name] = {int(index): pos for pos, index in enumerate(indices)}

    target_variants: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for seed in lock["seeds"]:
        target_variants[int(seed)] = {"clean": known_clean}
        for scenario in TARGET_SCENARIOS[1:]:
            corruption, severity_text = scenario.rsplit("_s", 1)
            if corruption not in CORRUPTIONS:
                raise ValueError(f"unsupported held-out corruption {scenario}")
            corrupted = CorruptedDataset(raw_target.dataset, clip.preprocess, corruption, int(severity_text), int(seed))
            target_variants[int(seed)][scenario] = _encode(
                clip,
                corrupted,
                target_indices,
                text_features_tensor,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )

    provenance = receipt_provenance(lock=lock, root=root, config_path=config_path)
    records: list[dict[str, Any]] = []
    for seed_value in lock["seeds"]:
        seed = int(seed_value)
        for order in lock["stream_orders"]:
            for scenario in TARGET_SCENARIOS:
                known = target_variants[seed][scenario]
                cases = [(None, None)] + [
                    (source, level) for source in OOD_SOURCES for level in CONTAMINATION_LEVELS
                ]
                for source_name, level in cases:
                    probabilities = known["probabilities"]
                    features = known["features"]
                    agreements = known["agreements"]
                    labels = target_labels.copy()
                    item_ids = [f"cifar100:{int(index)}" for index in target_indices]
                    selection_ref = None
                    if source_name is not None and level is not None:
                        selection_ref = selections[(source_name, seed, level)]
                        selected = selection_ref["indices"]
                        positions = np.asarray(
                            [source_positions[source_name][int(index)] for index in selected], dtype=np.int64
                        )
                        encoded = encoded_sources[source_name]
                        probabilities = np.concatenate([probabilities, encoded["probabilities"][positions]])
                        features = np.concatenate([features, encoded["features"][positions]])
                        agreements = np.concatenate([agreements, encoded["agreements"][positions]])
                        labels = np.concatenate([labels, np.full(len(selected), -1, dtype=np.int64)])
                        item_ids.extend(f"{source_name}:{int(index)}" for index in selected)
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
                    ordered_ids = [item_ids[int(index)] for index in stream_indices]
                    known_mask = ordered_labels >= 0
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
                        metric_mask=known_mask,
                    )
                    common = {
                        "schema_version": 1,
                        "evaluation_phase": "held_out",
                        "protocol_cycle": "v0.4.0",
                        "dataset": "cifar100",
                        "scenario": scenario,
                        "contamination": "clean" if level is None else f"ood_{int(level * 100):02d}",
                        "ood_source": source_name,
                        "stream_order": order,
                        "seed": seed,
                        "known_count": int(known_mask.sum()),
                        "ood_count": int((~known_mask).sum()),
                        "stream_item_ids": ordered_ids,
                        "split_manifest": {
                            "path": lock["heldout"]["source_split_manifest"],
                            "sha256": file_sha256(heldout_split_path),
                            "parent_split_sha256": base_split_hash,
                        },
                        "selection_manifest": None
                        if selection_ref is None
                        else {
                            "path": selection_ref["path"],
                            "sha256": selection_ref["sha256"],
                            "manifest_sha256": selection_ref["manifest_sha256"],
                        },
                        "provenance": provenance,
                    }
                    frozen_probs = ordered_probabilities[known_mask]
                    frozen_targets = ordered_labels[known_mask]
                    frozen = {
                        **common,
                        "method": "frozen",
                        "metrics": classification_metrics(frozen_probs, frozen_targets),
                        "actions": {"known_count": int(known_mask.sum()), "ood_count": int((~known_mask).sum())},
                    }
                    gated_record = {
                        **common,
                        "method": "gated",
                        "metrics": gated["metrics"],
                        "actions": gated["metrics"],
                    }
                    stem = (
                        f"{scenario}__{order}__seed{seed}__"
                        f"{common['contamination']}{'' if source_name is None else f'__{source_name}'}"
                    )
                    for record_method, record in (("frozen", frozen), ("gated", gated_record)):
                        records.append(record)
                        _write_json(receipt_dir / f"{record_method}__{stem}.json", record)

    fields = ["method", "scenario", "contamination", "ood_source", "stream_order", "seed", "known_count", "ood_count", "accuracy", "macro_f1", "ece", "brier", "updated_ood_count", "accepted_ood_count", "ood_cache_occupancy", "final_prototype_drift"]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            metrics = record["metrics"]
            writer.writerow({field: record.get(field, metrics.get(field, 0)) for field in fields})
    _write_json(
        output / "run_manifest.json",
        {
            "schema_version": 1,
            "status": "pass",
            "evaluation_phase": "held_out",
            "heldout_lock_sha256": lock_hash,
            "receipt_count": len(records),
            "receipt_digest": canonical_hash(records),
        },
    )
    print(f"Wrote {len(records)} held-out receipts to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
