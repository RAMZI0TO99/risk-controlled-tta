"""Sweep source-calibrated visual residual strengths on EuroSAT development data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from run_bounded_dev_matrix import encode_target, prepare_dataset, summarize_actions

from rctta.config import load_config
from rctta.datasets import CorruptedDataset, load_dataset
from rctta.evaluate import encode_probabilities
from rctta.metrics import classification_metrics
from rctta.model import FrozenCLIP
from rctta.stream_eval import calibrate_gate, embedding_ood_scores, evaluate_gated_stream
from rctta.streams import make_stream_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 23])
    parser.add_argument("--orders", nargs="+", choices=("random", "dirichlet"), default=["random", "dirichlet"])
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--ood-limit", type=int, default=32)
    parser.add_argument("--severity", type=int, default=3)
    parser.add_argument(
        "--corruptions",
        nargs="+",
        choices=("blur", "noise", "jpeg", "low_light"),
        default=["blur"],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dev_matrix/eurosat_residual_sweep"),
    )
    parser.add_argument("--residual-scales", nargs="+", type=float, default=[1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--max-logit-deltas", nargs="+", type=float, default=[1.0, 2.0, 4.0])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    root = Path(__file__).parents[1]
    output = args.output if args.output.is_absolute() else root / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_dir = root / "configs" / "splits"
    records: list[dict[str, object]] = []

    for seed in args.seeds:
        print(f"encoding eurosat seed={seed}", flush=True)
        clip = FrozenCLIP.load(
            model_name=config["model"]["name"],
            pretrained=config["model"]["pretrained"],
            device=config["model"]["device"],
            precision=config["model"]["precision"],
            force_quick_gelu=config["model"]["force_quick_gelu"],
            cache_dir="D:/Aenv/pro 4/.cache/open_clip",
        )
        source_dataset, source_indices, target_dataset, target_indices, class_names, target_labels = (
            prepare_dataset("eurosat", clip, config, int(config["datasets"]["split_seed"]), manifest_dir)
        )
        source_result = encode_target(clip, source_dataset, source_indices, class_names, agreement=False)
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
        target_order = make_stream_indices(target_labels, order="random", seed=seed)
        selected_target_indices = target_indices[target_order[: args.limit]]
        target_clean = encode_target(
            clip, target_dataset, selected_target_indices, class_names, agreement=True
        )
        raw_target = load_dataset("eurosat", config["project"]["data_root"], None, download=False)
        target_corruptions = {}
        for corruption in args.corruptions:
            corrupted = CorruptedDataset(
                raw_target.dataset, clip.preprocess, corruption, args.severity, seed
            )
            target_corruptions[f"{corruption}_s{args.severity}"] = encode_target(
                clip, corrupted, selected_target_indices, class_names, agreement=True
            )
        ood_info = load_dataset(
            "oxford_iiit_pet", config["project"]["data_root"], clip.preprocess, "test", download=False
        )
        rng = np.random.default_rng(seed + 10000)
        ood_indices = rng.permutation(len(ood_info.labels))[: args.ood_limit]
        ood_result = encode_probabilities(
            clip,
            ood_info.dataset,
            ood_indices,
            text_features_tensor,
            compute_agreement=True,
        )

        for residual_scale in args.residual_scales:
            for max_logit_delta in args.max_logit_deltas:
                for scenario, known in [("clean", target_clean), *target_corruptions.items()]:
                    for contamination, use_ood in (("clean", False), ("ood_20", True)):
                        probabilities = known["probabilities"]
                        features = known["features"]
                        agreements = known["agreements"]
                        labels = known["targets"].astype(np.int64)
                        if use_ood:
                            probabilities = np.concatenate([probabilities, ood_result["probabilities"]])
                            features = np.concatenate([features, ood_result["features"]])
                            agreements = np.concatenate([agreements, ood_result["agreements"]])
                            labels = np.concatenate(
                                [labels, np.full(len(ood_result["targets"]), -1, dtype=np.int64)]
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
                                visual_residual_scale=residual_scale,
                                max_logit_delta=max_logit_delta,
                                agreements=ordered_agreements,
                                ood_scores=embedding_ood_scores(ordered_features, text_features),
                                enable_updates=True,
                                metric_mask=known_mask,
                            )
                            frozen_metrics = classification_metrics(
                                ordered_probabilities[known_mask], ordered_labels[known_mask]
                            )
                            action = summarize_actions(
                                gated["decisions"], known_mask, gated["metrics"], calibrated.ood_threshold
                            )
                            records.append(
                                {
                                    "dataset": "eurosat",
                                    "scenario": scenario,
                                    "contamination": contamination,
                                    "stream_order": order,
                                    "seed": seed,
                                    "visual_residual_scale": residual_scale,
                                    "max_logit_delta": max_logit_delta,
                                    "frozen_accuracy": float(
                                        (
                                            ordered_probabilities[known_mask].argmax(axis=1)
                                            == ordered_labels[known_mask]
                                        ).mean()
                                    ),
                                    "frozen_ece": frozen_metrics["ece"],
                                    "frozen_brier": frozen_metrics["brier"],
                                    "gated_accuracy": gated["metrics"]["accuracy"],
                                    "gated_ece": gated["metrics"]["ece"],
                                    "gated_brier": gated["metrics"]["brier"],
                                    **action,
                                }
                            )
        print(f"completed eurosat seed={seed}", flush=True)

    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} residual sweep rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
