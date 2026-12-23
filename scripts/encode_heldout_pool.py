"""Encode one immutable held-out EuroSAT/CIFAR pool in an isolated process."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rctta.config import load_config
from rctta.datasets import CorruptedDataset, load_dataset
from rctta.evaluate import encode_probabilities
from rctta.model import FrozenCLIP
from rctta.protocol import heldout_lock_hash, load_manifest, verify_heldout_lock
from rctta.provenance import (
    canonical_hash,
    file_sha256,
    loaded_yaml,
    save_npz_with_hash,
    verify_lock_provenance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=("source", "target_clean", "ood", "corruption"), required=True)
    parser.add_argument("--corruption", choices=("blur", "noise", "jpeg", "low_light"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--lock", type=Path, default=Path("configs/heldout_evaluation_lock.yaml"))
    parser.add_argument("--parent-lock", type=Path, default=Path("configs/evaluation_lock.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def array_digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def encode_pool(
    clip: FrozenCLIP,
    dataset: object,
    indices: np.ndarray,
    text_features,
    *,
    batch_size: int,
    chunk_size: int,
    compute_agreement: bool,
) -> dict[str, np.ndarray]:
    index_array = np.asarray(indices, dtype=np.int64)
    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, len(index_array), chunk_size):
        stop = min(start + chunk_size, len(index_array))
        chunk = encode_probabilities(
            clip,
            dataset,
            index_array[start:stop],
            text_features,
            batch_size=batch_size,
            compute_agreement=compute_agreement,
        )
        if not compute_agreement:
            chunk["agreements"] = np.zeros(len(chunk["targets"]), dtype=np.float32)
        chunks.append(chunk)
        gc.collect()
    return {
        key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
        for key in ("probabilities", "features", "targets", "agreements")
    }


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.chunk_size < 1:
        raise ValueError("batch and chunk sizes must be positive")
    if args.pool == "corruption" and (args.corruption is None or args.seed is None):
        raise ValueError("corruption pools require --corruption and --seed")
    if args.pool != "corruption" and (args.corruption is not None or args.seed is not None):
        raise ValueError("--corruption and --seed are only valid for corruption pools")

    root = Path(__file__).parents[1]
    config_path = args.config if args.config.is_absolute() else root / args.config
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    parent_path = args.parent_lock if args.parent_lock.is_absolute() else root / args.parent_lock
    config = load_config(config_path)
    lock = loaded_yaml(lock_path)
    parent_lock = loaded_yaml(parent_path)
    verify_lock_provenance(parent_lock, root=root, config_path=config_path)
    verify_heldout_lock(
        lock,
        root=root,
        parent_lock=parent_lock,
        parent_lock_path=parent_path,
        config_path=config_path,
    )
    lock_hash = heldout_lock_hash(lock)

    output = args.output if args.output.is_absolute() else root / args.output
    metadata_path = output.with_suffix(output.suffix + ".json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite held-out pool artifact: {output}")

    parent_manifest_path = root / "configs" / "splits" / "eurosat_split.json"
    heldout_manifest_path = root / str(lock["heldout"]["source_split_manifest"])
    parent_manifest = load_manifest(parent_manifest_path)
    heldout_manifest = load_manifest(heldout_manifest_path)
    source_indices = np.asarray(parent_manifest["calibration_indices"], dtype=np.int64)
    target_indices = np.asarray(heldout_manifest["heldout_indices"], dtype=np.int64)
    if args.pool == "source":
        indices = source_indices
    elif args.pool in {"target_clean", "corruption"}:
        indices = target_indices
    else:
        indices = None

    print(f"loading OpenCLIP for held-out pool {args.pool}", flush=True)
    clip = FrozenCLIP.load(
        model_name=config["model"]["name"],
        pretrained=config["model"]["pretrained"],
        device=config["model"]["device"],
        precision=config["model"]["precision"],
        force_quick_gelu=config["model"]["force_quick_gelu"],
        cache_dir=root / ".cache" / "open_clip",
    )
    euro_info = load_dataset("eurosat", config["project"]["data_root"], clip.preprocess, download=False)
    class_names = euro_info.class_names
    text_features = clip.encode_text(class_names)
    if args.pool in {"source", "target_clean"}:
        result = encode_pool(
            clip,
            euro_info.dataset,
            indices,
            text_features,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            compute_agreement=True,
        )
    elif args.pool == "corruption":
        raw_euro_info = load_dataset("eurosat", config["project"]["data_root"], None, download=False)
        corrupted_dataset = CorruptedDataset(
            raw_euro_info.dataset,
            clip.preprocess,
            str(args.corruption),
            int(args.severity),
            int(args.seed),
        )
        result = encode_pool(
            clip,
            corrupted_dataset,
            indices,
            text_features,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            compute_agreement=True,
        )
    else:
        cifar_info = load_dataset("cifar10", config["project"]["data_root"], clip.preprocess, download=False)
        result = encode_pool(
            clip,
            cifar_info.dataset,
            np.arange(len(cifar_info.labels), dtype=np.int64),
            text_features,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            compute_agreement=True,
        )
        indices = np.arange(len(cifar_info.labels), dtype=np.int64)

    npz_hash = save_npz_with_hash(output, result)
    metadata = {
        "schema_version": 2,
        "dataset": "eurosat" if args.pool != "ood" else "cifar10",
        "pool": args.pool,
        "corruption": args.corruption,
        "seed": args.seed,
        "severity": args.severity if args.pool == "corruption" else None,
        "compute_agreement": True,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "heldout_lock_sha256": lock_hash,
        "config_sha256": lock["provenance"]["config_sha256"],
        "parent_manifest": parent_manifest_path.relative_to(root).as_posix(),
        "parent_manifest_sha256": parent_manifest["manifest_sha256"],
        "heldout_manifest": heldout_manifest_path.relative_to(root).as_posix(),
        "heldout_manifest_sha256": file_sha256(heldout_manifest_path),
        "item_ids_sha256": array_digest(indices),
        "item_count": len(indices),
        "labels_sha256": array_digest(result["targets"]),
        "feature_shape": list(result["features"].shape),
        "npz_sha256": npz_hash,
        "class_names_sha256": canonical_hash(class_names),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {output} ({len(indices)} items, sha256={npz_hash})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
