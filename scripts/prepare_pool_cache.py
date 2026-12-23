"""Prepare seed-invariant feature pools without retaining an OpenCLIP process."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from rctta.provenance import config_sha256, file_sha256

EUROSAT_CLASS_NAMES = [
    "Annual Crop Land",
    "Forest",
    "Herbaceous Vegetation Land",
    "Highway or Road",
    "Industrial Buildings",
    "Pasture Land",
    "Permanent Crop Land",
    "Residential Buildings",
    "River",
    "Sea or Lake",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("oxford_iiit_pet", "eurosat"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--manifest-dir", type=Path, default=Path("configs/splits"))
    parser.add_argument("--chunk-size", type=int, default=1024)
    return parser.parse_args()


def pet_root(data_root: Path) -> Path:
    return data_root / "oxford_iiit_pet" / "oxford-iiit-pet"


def pet_class_names(data_root: Path) -> list[str]:
    names: set[str] = set()
    for line in (pet_root(data_root) / "annotations" / "list.txt").read_text(
        encoding="utf-8"
    ).splitlines():
        token = line.split()[0]
        match = re.match(r"^(.+)_\d+$", token)
        if match:
            names.add(match.group(1).replace("_", " ").title())
    return sorted(names)


def pet_test_count(data_root: Path) -> int:
    return sum(
        1
        for line in (pet_root(data_root) / "annotations" / "test.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    )


def eurosat_count(data_root: Path) -> int:
    return sum(
        1
        for path in (data_root / "eurosat" / "eurosat" / "2750").rglob("*.jpg")
        if path.is_file()
    )


def run_worker(
    root: Path,
    dataset: str,
    pool: str,
    config: Path,
    split_seed: int,
    manifest_dir: Path,
    output: Path,
    *,
    class_names: list[str] | None = None,
    start: int | None = None,
    stop: int | None = None,
) -> None:
    command = [
        sys.executable,
        str(root / "scripts" / "encode_pool_cache.py"),
        "--dataset",
        dataset,
        "--pool",
        pool,
        "--config",
        str(config),
        "--split-seed",
        str(split_seed),
        "--manifest-dir",
        str(manifest_dir),
    ]
    if class_names is not None:
        command.extend(["--class-names", *class_names])
    if start is not None:
        command.extend(["--start", str(start)])
    if stop is not None:
        command.extend(["--stop", str(stop)])
    command.extend(["--output", str(output)])
    subprocess.run(command, cwd=root, check=True)


def encode_ood_range(
    root: Path,
    dataset: str,
    config: Path,
    split_seed: int,
    manifest_dir: Path,
    cache_root: Path,
    class_names: list[str],
    start: int,
    stop: int,
) -> list[dict[str, np.ndarray]]:
    output = cache_root / f"ood_{start:06d}_{stop:06d}.npz"
    try:
        run_worker(
            root,
            dataset,
            "ood",
            config,
            split_seed,
            manifest_dir,
            output,
            class_names=class_names,
            start=start,
            stop=stop,
        )
    except subprocess.CalledProcessError:
        if output.exists():
            output.unlink()
        if stop - start <= 64:
            raise
        midpoint = start + (stop - start) // 2
        print(f"retrying OOD range {start}:{stop} as {start}:{midpoint} and {midpoint}:{stop}", flush=True)
        return encode_ood_range(
            root,
            dataset,
            config,
            split_seed,
            manifest_dir,
            cache_root,
            class_names,
            start,
            midpoint,
        ) + encode_ood_range(
            root,
            dataset,
            config,
            split_seed,
            manifest_dir,
            cache_root,
            class_names,
            midpoint,
            stop,
        )
    with np.load(output) as encoded:
        result = [{key: np.asarray(encoded[key]).copy() for key in encoded.files}]
    output.unlink()
    return result


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    config = args.config if args.config.is_absolute() else root / args.config
    manifest_dir = args.manifest_dir if args.manifest_dir.is_absolute() else root / args.manifest_dir
    import yaml

    config_payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    data_root = root / str(config_payload["project"]["data_root"])
    target_class_names = pet_class_names(data_root) if args.dataset == "oxford_iiit_pet" else EUROSAT_CLASS_NAMES
    ood_name = "eurosat" if args.dataset == "oxford_iiit_pet" else "oxford_iiit_pet"
    ood_count = eurosat_count(data_root) if ood_name == "eurosat" else pet_test_count(data_root)
    cache_root = root / ".cache" / "stress_pool_encodes_v0.2.0" / args.dataset
    cache_root.mkdir(parents=True, exist_ok=True)
    for path in cache_root.glob("ood_*.npz"):
        path.unlink()

    source_output = cache_root / "source.npz"
    clean_output = cache_root / "clean.npz"
    ood_output = cache_root / "ood.npz"
    split_manifest_path = manifest_dir / f"{args.dataset}_split.json"
    expected_config_sha = config_sha256(config)
    expected_split_sha = file_sha256(split_manifest_path)

    run_worker(root, args.dataset, "source", config, args.split_seed, manifest_dir, source_output)
    run_worker(root, args.dataset, "clean", config, args.split_seed, manifest_dir, clean_output)

    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, ood_count, args.chunk_size):
        stop = min(start + args.chunk_size, ood_count)
        chunks.extend(
            encode_ood_range(
                root,
                args.dataset,
                config,
                args.split_seed,
                manifest_dir,
                cache_root,
                target_class_names,
                start,
                stop,
            )
        )
    np.savez_compressed(
        ood_output,
        **{
            key: np.concatenate([chunk[key] for chunk in chunks], axis=0)
            for key in ("probabilities", "features", "targets", "agreements")
        },
    )
    with np.load(source_output) as source_npz:
        source_count = int(source_npz["targets"].shape[0])
    with np.load(clean_output) as clean_npz:
        clean_count = int(clean_npz["targets"].shape[0])
    manifest = {
        "schema_version": 2,
        "dataset": args.dataset,
        "split_seed": args.split_seed,
        "config_sha256": expected_config_sha,
        "split_manifest": split_manifest_path.relative_to(root).as_posix(),
        "split_manifest_sha256": expected_split_sha,
        "compute_agreement": True,
        "source_count": source_count,
        "clean_count": clean_count,
        "ood_count": ood_count,
        "files": {
            "source.npz": file_sha256(source_output),
            "clean.npz": file_sha256(clean_output),
            "ood.npz": file_sha256(ood_output),
        },
    }
    (cache_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"prepared {args.dataset} pools", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
