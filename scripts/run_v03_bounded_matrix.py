"""Run a small development matrix for repaired gated adaptation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rctta.config import load_config
from rctta.corruptions import CORRUPTIONS
from rctta.datasets import CorruptedDataset
from rctta.evaluate import encode_probabilities, evaluate_zero_shot
from rctta.metrics import classification_metrics
from rctta.model import FrozenCLIP
from rctta.provenance import canonical_hash, file_sha256, loaded_yaml, lock_sha256
from rctta.splits import get_or_create_stratified_split
from rctta.stream_eval import calibrate_gate, embedding_ood_scores, evaluate_gated_stream
from rctta.streams import make_stream_indices
from rctta.tta_vlm_adapter import evaluate_tda_stream
from rctta.v03_datasets import load_v03_dataset
from rctta.v03_protocol import validate_prompt_mapping

DATASETS = ("oxford_iiit_pet", "eurosat")
ORDERS = ("random", "dirichlet")
SEEDS = (17, 23)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/v0.3.0_bounded.yaml"))
    parser.add_argument(
        "--protocol-lock", type=Path, default=Path("configs/v0.3.0_protocol_lock.yaml")
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--orders", nargs="+", choices=ORDERS, default=list(ORDERS))
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--contamination-levels", nargs="+")
    parser.add_argument(
        "--ood-source",
        choices=("auto", "oxford_iiit_pet", "eurosat", "cifar10", "cifar100"),
        default="auto",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ood-limit", type=int)
    parser.add_argument(
        "--output", type=Path, default=Path("results/dev_matrix/v0.3_bounded_cifar100")
    )
    return parser.parse_args()


def load_protocol_contract(root: Path, lock_path: Path, config_path: Path) -> tuple[dict, dict]:
    lock_path = lock_path if lock_path.is_absolute() else root / lock_path
    config_path = config_path if config_path.is_absolute() else root / config_path
    lock = loaded_yaml(lock_path)
    if lock.get("provenance", {}).get("lock_sha256") != lock_sha256(lock):
        raise ValueError(f"v0.3 protocol lock self-hash mismatch: {lock_path}")
    evaluation_config = lock.get("bootstrap", {}).get("evaluation_config", {})
    if evaluation_config.get("path") != config_path.relative_to(root).as_posix():
        raise ValueError("bounded config does not match the v0.3 protocol lock")
    if file_sha256(config_path) != evaluation_config.get("sha256"):
        raise ValueError(f"bounded config hash mismatch: {config_path}")
    suite = lock.get("protocol", {}).get("heldout_corruption_suite")
    if not isinstance(suite, dict):
        raise TypeError("v0.3 protocol lock is missing heldout_corruption_suite")
    validate_prompt_mapping(root / "configs" / "prompt_mappings.yaml")
    return lock, suite


def prepare_dataset(
    dataset_name: str, clip: FrozenCLIP, config: dict, split_seed: int, manifest_dir: Path
) -> tuple:
    root = config["project"]["data_root"]
    if dataset_name == "oxford_iiit_pet":
        source_info = load_v03_dataset(
            dataset_name, root, clip.preprocess, "trainval", download=False
        )
        target_info = load_v03_dataset(
            dataset_name, root, clip.preprocess, "test", download=False
        )
        source_indices = np.arange(len(source_info.labels), dtype=np.int64)
        target_indices = np.arange(len(target_info.labels), dtype=np.int64)
        return (
            source_info.dataset,
            source_indices,
            target_info.dataset,
            target_indices,
            source_info.class_names,
            np.asarray(target_info.labels, dtype=np.int64),
        )
    info = load_v03_dataset(dataset_name, root, clip.preprocess, download=False)
    source_indices, target_indices, _, _ = get_or_create_stratified_split(
        manifest_dir / f"{dataset_name}_split.json",
        dataset=dataset_name,
        labels=info.labels,
        calibration_fraction=config["datasets"]["calibration_fraction"],
        target_fraction=config["datasets"]["target_fraction"],
        split_seed=split_seed,
    )
    return (
        info.dataset,
        source_indices,
        info.dataset,
        target_indices,
        info.class_names,
        np.asarray([info.labels[index] for index in target_indices], dtype=np.int64),
    )


def encode_target(
    clip: FrozenCLIP,
    dataset,
    indices: np.ndarray,
    class_names: list[str],
    *,
    agreement: bool,
) -> dict:
    return evaluate_zero_shot(
        clip, dataset, indices, class_names, compute_agreement=agreement
    )


def summarize_actions(
    decisions: list[dict], known_mask: np.ndarray, metrics: dict, ood_threshold: float
) -> dict[str, object]:
    known_mask = np.asarray(known_mask, dtype=bool)
    adapted = np.asarray([bool(item["adapt"]) for item in decisions], dtype=bool)
    updated = np.asarray([bool(item["updated"]) for item in decisions], dtype=bool)
    changed = np.asarray([bool(item["prediction_change"]) for item in decisions], dtype=bool)
    classes = np.asarray([int(item["predicted_class"]) for item in decisions], dtype=np.int64)
    updated_classes, update_counts = np.unique(classes[updated], return_counts=True)
    del updated_classes
    ood_mask = ~known_mask

    def rate(values: np.ndarray, mask: np.ndarray) -> float:
        return float(values[mask].mean()) if mask.any() else 0.0

    return {
        "known_count": int(known_mask.sum()),
        "ood_count": int(ood_mask.sum()),
        "total_count": len(known_mask),
        "accepted_known_count": int((adapted & known_mask).sum()),
        "accepted_ood_count": int((adapted & ood_mask).sum()),
        "updated_known_count": int((updated & known_mask).sum()),
        "updated_ood_count": int((updated & ood_mask).sum()),
        "ood_update_rate": rate(updated, ood_mask),
        "known_update_rate": rate(updated, known_mask),
        "all_update_rate": rate(updated, np.ones(len(known_mask), dtype=bool)),
        "known_adaptation_rate": rate(adapted, known_mask),
        "ood_adaptation_rate": rate(adapted, ood_mask),
        "all_adaptation_rate": rate(adapted, np.ones(len(known_mask), dtype=bool)),
        "known_prediction_change_rate": rate(changed, known_mask),
        "ood_prediction_change_rate": rate(changed, ood_mask),
        "all_prediction_change_rate": rate(changed, np.ones(len(known_mask), dtype=bool)),
        "updated_class_count": len(update_counts),
        "max_updates_one_class": int(update_counts.max()) if len(update_counts) else 0,
        "final_prototype_drift": float(metrics["final_prototype_drift"]),
        "ood_threshold": float(ood_threshold),
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    root = Path(__file__).parents[1]
    lock, corruption_suite = load_protocol_contract(root, args.protocol_lock, args.config)
    config_path = args.config if args.config.is_absolute() else root / args.config
    config_digest = file_sha256(config_path)
    output = args.output if args.output.is_absolute() else root / args.output
    output.mkdir(parents=True, exist_ok=True)
    split_seed = int(config["datasets"]["split_seed"])
    manifest_dir = root / "configs" / "splits"
    limit = int(args.limit or config.get("evaluation", {}).get("target_limit", 128))
    ood_limit = int(args.ood_limit or config.get("evaluation", {}).get("ood_limit", 32))
    scenario_names = tuple(args.scenarios or config.get("evaluation", {}).get("scenarios", []))
    contamination_names = tuple(
        args.contamination_levels
        or config.get("evaluation", {}).get("contamination_levels", ["clean", "ood_20"])
    )
    if not scenario_names:
        scenario_names = ("clean", "blur_s3")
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
        if scenario_name not in corruption_suite.get("scenarios", []):
            raise ValueError(f"scenario {scenario_name} is not locked in the v0.3 protocol")
    if args.ood_source != "auto" and args.ood_source != corruption_suite.get("ood_source"):
        raise ValueError("bounded OOD source must match the v0.3 protocol lock")
    for contamination_name in contamination_names:
        if contamination_name == "clean":
            continue
        if not contamination_name.startswith("ood_"):
            raise ValueError(f"invalid contamination level {contamination_name}")
        try:
            level = int(contamination_name.removeprefix("ood_")) / 100.0
        except ValueError as error:
            raise ValueError(f"invalid contamination level {contamination_name}") from error
        if not 0.0 < level < 1.0:
            raise ValueError(f"invalid contamination level {contamination_name}")
    records: list[dict[str, object]] = []

    for dataset_name in args.datasets:
        for seed in args.seeds:
            print(f"encoding {dataset_name} seed={seed}", flush=True)
            clip = FrozenCLIP.load(
                model_name=config["model"]["name"],
                pretrained=config["model"]["pretrained"],
                device=config["model"]["device"],
                precision=config["model"]["precision"],
                force_quick_gelu=config["model"]["force_quick_gelu"],
                cache_dir=root / ".cache" / "open_clip",
            )
            source_dataset, source_indices, target_dataset, target_indices, class_names, target_labels = prepare_dataset(
                dataset_name, clip, config, split_seed, manifest_dir
            )
            source_result = encode_target(
                clip, source_dataset, source_indices, class_names, agreement=False
            )
            text_features_tensor = clip.encode_text(class_names)
            text_features = text_features_tensor.cpu().numpy()
            calibrated = calibrate_gate(
                source_result["features"],
                source_result["probabilities"],
                source_result["targets"],
                shift_quantile=config["adaptation"]["shift_quantile"],
                confidence_quantile=config["adaptation"]["confidence_quantile"],
                agreement_threshold=config["adaptation"]["agreement_threshold"],
                ood_quantile=config["adaptation"]["ood_quantile"],
                min_pseudolabel_precision=config["adaptation"]["min_pseudolabel_precision"],
                known_ood_scores=embedding_ood_scores(source_result["features"], text_features),
            )
            target_order = make_stream_indices(
                target_labels,
                order="random",
                seed=seed,
            )
            selected_target_indices = target_indices[target_order[:limit]]
            ood_name = (
                corruption_suite["ood_source"]
                if args.ood_source == "auto"
                else args.ood_source
            )
            ood_split = "test" if ood_name == "oxford_iiit_pet" else None
            ood_info = load_v03_dataset(
                ood_name, config["project"]["data_root"], clip.preprocess, ood_split, download=False
            )
            rng = np.random.default_rng(seed + 10000)
            ood_indices = rng.permutation(len(ood_info.labels))[:ood_limit]
            ood_result = encode_probabilities(
                clip,
                ood_info.dataset,
                ood_indices,
                text_features_tensor,
                compute_agreement=True,
            )

            scenarios: list[tuple[str, object, np.ndarray]] = []
            known_clean = encode_target(
                clip, target_dataset, selected_target_indices, class_names, agreement=True
            )
            raw_target = load_v03_dataset(
                dataset_name,
                config["project"]["data_root"],
                None,
                "test" if dataset_name == "oxford_iiit_pet" else None,
                download=False,
            )
            for scenario_name in scenario_names:
                if scenario_name == "clean":
                    scenarios.append((scenario_name, target_dataset, selected_target_indices))
                    continue
                corruption_name, severity_text = scenario_name.rsplit("_s", 1)
                corrupted = CorruptedDataset(
                    raw_target.dataset,
                    clip.preprocess,
                    corruption_name,
                    int(severity_text),
                    seed,
                )
                scenarios.append((scenario_name, corrupted, selected_target_indices))
            for scenario, scenario_dataset, scenario_indices in scenarios:
                known = known_clean if scenario == "clean" else encode_target(
                    clip, scenario_dataset, scenario_indices, class_names, agreement=True
                )
                for contamination in contamination_names:
                    use_ood = contamination != "clean"
                    probabilities = known["probabilities"]
                    features = known["features"]
                    agreements = known["agreements"]
                    labels = known["targets"].astype(np.int64)
                    if use_ood:
                        level = int(contamination.removeprefix("ood_")) / 100.0
                        selection_count = int(np.ceil(level / (1.0 - level) * len(labels)))
                        if selection_count > len(ood_result["targets"]):
                            raise ValueError(
                                f"ood-limit {len(ood_result['targets'])} is too small for {contamination}"
                            )
                        probabilities = np.concatenate(
                            [known["probabilities"], ood_result["probabilities"][:selection_count]]
                        )
                        features = np.concatenate(
                            [known["features"], ood_result["features"][:selection_count]]
                        )
                        agreements = np.concatenate(
                            [known["agreements"], ood_result["agreements"][:selection_count]]
                        )
                        labels = np.concatenate(
                            [labels, np.full(selection_count, -1, dtype=np.int64)]
                        )
                    for order in args.orders:
                        stream_indices = make_stream_indices(
                            labels,
                            order=order,
                            seed=seed,
                            dirichlet_alpha=config["stream"]["dirichlet_alpha"],
                            dirichlet_num_slots=config["stream"]["dirichlet_num_slots"],
                            ood_interleave=config["stream"]["ood_interleave"],
                        )
                        ordered_features = features[stream_indices]
                        ordered_probabilities = probabilities[stream_indices]
                        ordered_labels = labels[stream_indices]
                        ordered_agreements = agreements[stream_indices]
                        known_mask = ordered_labels >= 0
                        gated = evaluate_gated_stream(
                            features=ordered_features,
                            base_probabilities=ordered_probabilities,
                            targets=ordered_labels,
                            text_features=text_features,
                            logit_scale=float(clip.logit_scale.item()),
                            calibrated=calibrated,
                            ema_rate=config["adaptation"]["ema_rate"],
                            anchor_cosine_floor=config["adaptation"]["anchor_cosine_floor"],
                            max_updates_per_class=config["adaptation"]["max_updates_per_class"],
                            visual_residual_scale=config["adaptation"]["visual_residual_scale"],
                            max_logit_delta=config["adaptation"]["max_logit_delta"],
                            agreements=ordered_agreements,
                            ood_scores=embedding_ood_scores(ordered_features, text_features),
                            enable_updates=True,
                            metric_mask=known_mask,
                        )
                        tda = evaluate_tda_stream(
                            dataset_name=dataset_name,
                            features=ordered_features,
                            targets=ordered_labels,
                            text_features=text_features,
                            logit_scale=float(clip.logit_scale.item()),
                            metric_mask=known_mask,
                        )
                        action = summarize_actions(
                            gated["decisions"], known_mask, gated["metrics"], calibrated.ood_threshold
                        )
                        frozen_metrics = classification_metrics(
                            ordered_probabilities[known_mask], ordered_labels[known_mask]
                        )
                        records.append(
                            {
                                "dataset": dataset_name,
                                "protocol_lock_sha256": lock["provenance"]["lock_sha256"],
                                "config_sha256": config_digest,
                                "ood_source": ood_name,
                                "scenario": scenario,
                                "contamination": contamination,
                                "stream_order": order,
                                "seed": seed,
                                "frozen_accuracy": frozen_metrics["accuracy"],
                                "frozen_ece": frozen_metrics["ece"],
                                "frozen_brier": frozen_metrics["brier"],
                                "gated_accuracy": gated["metrics"]["accuracy"],
                                "gated_ece": gated["metrics"]["ece"],
                                "gated_brier": gated["metrics"]["brier"],
                                "tda_accuracy": tda.metrics["accuracy"],
                                "tda_ece": tda.metrics["ece"],
                                "tda_brier": tda.metrics["brier"],
                                "tda_prediction_change_rate": tda.metrics["prediction_change_rate"],
                                "tda_prediction_change_rate_known": tda.metrics[
                                    "prediction_change_rate_known"
                                ],
                                "tda_prediction_change_rate_ood": tda.metrics[
                                    "prediction_change_rate_ood"
                                ],
                                "tda_total_samples": tda.metrics["total_samples"],
                                "tda_known_samples": tda.metrics["known_samples"],
                                "tda_ood_samples": tda.metrics["ood_samples"],
                                "tda_positive_cache_size": tda.metrics["positive_cache_size"],
                                "tda_negative_cache_size": tda.metrics["negative_cache_size"],
                                "tda_positive_cache_known_size": tda.metrics[
                                    "positive_cache_known_size"
                                ],
                                "tda_positive_cache_ood_size": tda.metrics[
                                    "positive_cache_ood_size"
                                ],
                                "tda_positive_cache_untracked_size": tda.metrics[
                                    "positive_cache_untracked_size"
                                ],
                                "tda_negative_cache_known_size": tda.metrics[
                                    "negative_cache_known_size"
                                ],
                                "tda_negative_cache_ood_size": tda.metrics[
                                    "negative_cache_ood_size"
                                ],
                                "tda_negative_cache_untracked_size": tda.metrics[
                                    "negative_cache_untracked_size"
                                ],
                                "tda_positive_inserted_count": tda.metrics[
                                    "positive_inserted_count"
                                ],
                                "tda_positive_inserted_known_count": tda.metrics[
                                    "positive_inserted_known_count"
                                ],
                                "tda_positive_inserted_ood_count": tda.metrics[
                                    "positive_inserted_ood_count"
                                ],
                                "tda_negative_inserted_count": tda.metrics[
                                    "negative_inserted_count"
                                ],
                                "tda_negative_inserted_known_count": tda.metrics[
                                    "negative_inserted_known_count"
                                ],
                                "tda_negative_inserted_ood_count": tda.metrics[
                                    "negative_inserted_ood_count"
                                ],
                                "tda_positive_evicted_count": tda.metrics[
                                    "positive_evicted_count"
                                ],
                                "tda_positive_evicted_known_count": tda.metrics[
                                    "positive_evicted_known_count"
                                ],
                                "tda_positive_evicted_ood_count": tda.metrics[
                                    "positive_evicted_ood_count"
                                ],
                                "tda_negative_evicted_count": tda.metrics[
                                    "negative_evicted_count"
                                ],
                                "tda_negative_evicted_known_count": tda.metrics[
                                    "negative_evicted_known_count"
                                ],
                                "tda_negative_evicted_ood_count": tda.metrics[
                                    "negative_evicted_ood_count"
                                ],
                                **action,
                            }
                        )
                        print(f"  completed {dataset_name} {scenario} {contamination} {order} seed={seed}", flush=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    receipt_dir = output / "receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_records: list[dict[str, object]] = []
    for record in records:
        receipt = {
            "schema_version": 1,
            "evaluation_phase": "development",
            **record,
        }
        receipt_records.append(receipt)
        receipt_path = receipt_dir / (
            f"{record['dataset']}__{record['scenario']}__{record['contamination']}__"
            f"{record['stream_order']}__seed{record['seed']}.json"
        )
        receipt_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    ood_artifact = next(
        item
        for item in lock["bootstrap"]["external_artifacts"]
        if item["id"] == "cifar100_python_archive"
    )
    run_manifest = {
        "schema_version": 1,
        "status": "pass",
        "protocol_lock_sha256": lock["provenance"]["lock_sha256"],
        "config_path": Path(args.config).as_posix(),
        "config_sha256": config_digest,
        "known_datasets": list(args.datasets),
        "ood_source": corruption_suite["ood_source"],
        "scenarios": list(scenario_names),
        "contamination_levels": list(contamination_names),
        "orders": list(args.orders),
        "seeds": list(args.seeds),
        "known_limit": limit,
        "ood_limit": ood_limit,
        "row_count": len(records),
        "row_digest": canonical_hash(records),
        "receipt_count": len(receipt_records),
        "receipt_digest": canonical_hash(receipt_records),
        "ood_artifact": {
            "id": ood_artifact["id"],
            "relative_path": ood_artifact["relative_path"],
            "size_bytes": int(ood_artifact["size_bytes"]),
            "sha256": ood_artifact["sha256"],
        },
        "safety": {
            "max_updated_ood_count": max(int(item["updated_ood_count"]) for item in records),
            "max_accepted_ood_count": max(int(item["accepted_ood_count"]) for item in records),
            "max_final_prototype_drift": max(
                float(item["final_prototype_drift"]) for item in records
            ),
        },
    }
    (output / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(records)} bounded development rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
