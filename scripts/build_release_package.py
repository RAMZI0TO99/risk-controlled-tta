"""Deterministically build and self-verify a release results package."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import zipfile
from pathlib import Path

from rctta.provenance import file_sha256, loaded_yaml, lock_sha256

FIXED_ZIP_TIME = (2026, 12, 26, 0, 0, 0)
ROOT_FILES = (
    ".gitattributes",
    "AUDIT.md",
    "BUILD_PLAN.md",
    "IEEE_Risk_Controlled_TTA_VLM_Research_Proposal.md",
    "LICENSE",
    "PHASE2_LIVE_AUDIT_v0.2.1.md",
    "README.md",
    "REPRODUCE.md",
    "STATUS.md",
    "V0.2.1_MAINTENANCE.md",
    "V0.3.0_BOUNDED_MATRIX.md",
    "V0.3.0_BOOTSTRAP.md",
    "pyproject.toml",
    "uv.lock",
)
TRACKED_DIRS = ("configs", "src", "scripts", "tests")
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
HISTORICAL_SCALE20_FILES = (
    "results/stress_matrix/final_scale20_dev_v4/summary.csv",
    "results/stress_matrix/final_scale20_dev_v4/summary.json",
    "results/stress_matrix/final_scale20_dev_v4/paired_intervals.csv",
    "results/stress_matrix/final_scale20_dev_v4/paired_intervals.json",
    "results/stress_matrix/final_scale20_dev_v4/receipt_audit.json",
    "results/stress_matrix/final_scale20_dev_v4/receipt_audit.md",
    "results/dev_matrix/final_scale20_dev_gate.json",
    "results/dev_matrix/final_scale20_dev_gate.md",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", type=Path, default=Path("configs/final_protocol_lock.yaml"))
    parser.add_argument("--package-name", default="final_results_v0.2.1_scale4_2026-12-26")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--created-utc", default="2026-12-26T00:00:00+00:00")
    return parser.parse_args()


def _canonical_manifest_hash(manifest: dict) -> str:
    body = dict(manifest)
    body["manifest_sha256"] = None
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _collect_dir(root: Path, relative_dir: str) -> list[str]:
    base = root / relative_dir
    if not base.is_dir():
        raise FileNotFoundError(f"Missing required directory for package: {base}")
    paths: list[str] = []
    for path in sorted(base.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink forbidden in release package inputs: {path}")
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in EXCLUDED_PARTS for part in rel.parts):
            continue
        if path.suffix in EXCLUDED_SUFFIXES:
            continue
        paths.append(rel.as_posix())
    return paths


def collect_package_files(root: Path, lock: dict) -> list[str]:
    collected: set[str] = set()
    for rel in ROOT_FILES:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing required root file for package: {path}")
        collected.add(rel)

    for directory in TRACKED_DIRS:
        collected.update(_collect_dir(root, directory))

    results_cfg = lock["results"]
    for key in ("candidate_development_run", "heldout_run"):
        collected.update(_collect_dir(root, str(results_cfg[key])))

    for rel in HISTORICAL_SCALE20_FILES:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing historical scale-20 reference file: {path}")
        collected.add(rel)

    root_resolved = root.resolve()
    for artifact in lock.get("artifacts", []):
        rel = str(artifact["path"]).replace("\\", "/")
        path = (root / rel).resolve()
        if not path.is_relative_to(root_resolved):
            raise ValueError(f"Lock-referenced artifact escapes repository root: {rel}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing lock-referenced artifact: {path}")
        actual = file_sha256(path)
        if actual != artifact["sha256"]:
            raise ValueError(
                f"Artifact hash mismatch for {rel}: expected {artifact['sha256']}, got {actual}"
            )
        collected.add(rel)

    if (root / ".git").exists():
        tracked_set = set(
            subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
        )
        tracked_candidates = {
            rel
            for rel in collected
            if rel in ROOT_FILES or any(rel.startswith(f"{d}/") for d in TRACKED_DIRS)
        }
        untracked_strays = sorted(tracked_candidates - tracked_set)
        if untracked_strays:
            raise ValueError(
                f"Refusing to package untracked files inside tracked directories: {untracked_strays}"
            )

    return sorted(collected)


def verify_package(unpacked_dir: Path, zip_path: Path, expected_package_name: str) -> dict[str, object]:
    manifest_path = unpacked_dir / "PACKAGE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_manifest_sha = manifest["manifest_sha256"]
    actual_manifest_sha = _canonical_manifest_hash(manifest)
    if actual_manifest_sha != expected_manifest_sha:
        raise ValueError(
            f"PACKAGE_MANIFEST.json self-hash mismatch: {actual_manifest_sha} != {expected_manifest_sha}"
        )

    expected_by_zip_name: dict[str, tuple[int, str]] = {}
    unpacked_resolved = unpacked_dir.resolve()
    for entry in manifest["files"]:
        rel = entry["path"]
        file_path = (unpacked_dir / rel).resolve()
        if not file_path.is_relative_to(unpacked_resolved):
            raise ValueError(f"Manifest path escapes unpacked package directory: {rel}")
        if file_path.is_symlink() or not file_path.is_file():
            raise FileNotFoundError(f"Missing or symlink unpacked manifest file: {file_path}")
        size = file_path.stat().st_size
        digest = file_sha256(file_path)
        if size != entry["size"] or digest != entry["sha256"]:
            raise ValueError(f"Unpacked file mismatch for {rel}")
        expected_by_zip_name[f"{expected_package_name}/{rel}"] = (size, digest)

    manifest_bytes = manifest_path.read_bytes()
    expected_by_zip_name[f"{expected_package_name}/PACKAGE_MANIFEST.json"] = (
        len(manifest_bytes),
        hashlib.sha256(manifest_bytes).hexdigest(),
    )

    with zipfile.ZipFile(zip_path, "r") as archive:
        seen_names: set[str] = set()
        file_entries: list[str] = []
        for info in archive.infolist():
            name = info.filename
            if name in seen_names:
                raise ValueError(f"Duplicate ZIP entry: {name}")
            seen_names.add(name)
            if (
                name.startswith("/")
                or "\\" in name
                or ":" in name
                or Path(name).is_absolute()
                or ".." in Path(name).parts
            ):
                raise ValueError(f"Unsafe ZIP path: {name}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"Symlink entry forbidden in release ZIP: {name}")
            if name.endswith("/"):
                continue
            file_entries.append(name)
            if name not in expected_by_zip_name:
                raise ValueError(f"Unexpected ZIP entry not in manifest: {name}")
            data = archive.read(name)
            expected_size, expected_sha = expected_by_zip_name[name]
            if len(data) != expected_size or hashlib.sha256(data).hexdigest() != expected_sha:
                raise ValueError(f"ZIP entry byte/hash mismatch for {name}")

    if len(file_entries) != len(manifest["files"]) + 1:
        raise ValueError(
            f"ZIP entry count mismatch: got {len(file_entries)}, expected {len(manifest['files']) + 1}"
        )

    return {
        "package_name": expected_package_name,
        "zip_path": zip_path.as_posix(),
        "zip_size": zip_path.stat().st_size,
        "zip_sha256": file_sha256(zip_path),
        "manifest_sha256": actual_manifest_sha,
        "file_count": len(manifest["files"]),
        "zip_entry_count": len(file_entries),
    }


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    if args.package_name == "final_results_scale4_2026-12-23":
        raise ValueError("Refusing to overwrite historical v0.1.1 release package")

    lock = loaded_yaml(lock_path)
    if lock.get("provenance", {}).get("lock_sha256") != lock_sha256(lock):
        raise ValueError("final_protocol_lock.yaml canonical lock_sha256 mismatch")
    selected = lock["selected_setting"]
    rel_files = collect_package_files(root, lock)

    unpacked_dir = output_dir / args.package_name
    zip_path = output_dir / f"{args.package_name}.zip"
    resolved_unpacked = unpacked_dir.resolve()
    resolved_output = output_dir.resolve()
    resolved_root = root.resolve()
    if resolved_unpacked.parent != resolved_output or resolved_unpacked == resolved_root:
        raise ValueError(f"Refusing unsafe unpacked package directory: {resolved_unpacked}")
    if unpacked_dir.exists():
        shutil.rmtree(unpacked_dir)
    unpacked_dir.mkdir(parents=True, exist_ok=False)

    manifest_files: list[dict[str, object]] = []
    for rel in rel_files:
        source = root / rel
        if source.is_symlink():
            raise ValueError(f"Refusing to copy symlink into release package: {rel}")
        dest = unpacked_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        manifest_files.append(
            {
                "path": rel,
                "size": dest.stat().st_size,
                "sha256": file_sha256(dest),
            }
        )

    manifest = {
        "schema_version": 2,
        "package_name": args.package_name,
        "created_utc": args.created_utc,
        "selected_setting": f"visual_residual_scale={selected['visual_residual_scale']}",
        "final_protocol_lock_sha256": lock["provenance"]["lock_sha256"],
        "files": manifest_files,
        "manifest_sha256": None,
    }
    manifest["manifest_sha256"] = _canonical_manifest_hash(manifest)
    manifest_path = unpacked_dir / "PACKAGE_MANIFEST.json"
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        all_members = [*rel_files, "PACKAGE_MANIFEST.json"]
        for rel in sorted(all_members):
            disk_path = unpacked_dir / rel
            info = zipfile.ZipInfo(
                filename=f"{args.package_name}/{rel}",
                date_time=FIXED_ZIP_TIME,
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100644) << 16
            archive.writestr(info, disk_path.read_bytes())

    summary = verify_package(unpacked_dir, zip_path, args.package_name)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
