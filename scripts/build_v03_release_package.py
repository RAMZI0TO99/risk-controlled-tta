"""Build and self-verify the deterministic v0.3.2 maintenance package."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import zipfile
from collections.abc import Iterable
from pathlib import Path

from rctta.provenance import file_sha256, loaded_yaml
from rctta.v03_heldout import verify_v03_heldout_lock

FIXED_ZIP_TIME = (2026, 12, 26, 0, 0, 0)
RESULTS_ROOT = Path(
    "results/heldout_matrix/heldout_v0.3.1_cifar100_maintenance_6df9c3087a70"
)
POOL_ROOT = Path(".cache/heldout_pool_encodes_v0.3.0/eurosat")
ROOT_FILES = (
    ".gitattributes",
    ".github/workflows/v03-ci.yml",
    "LICENSE",
    "README.md",
    "STATUS.md",
    "V0.3.0_BOOTSTRAP.md",
    "V0.3.0_BOUNDED_MATRIX.md",
    "V0.3.0_HELDOUT.md",
    "V0.3.1_MAINTENANCE.md",
    "V0.3.2_MAINTENANCE.md",
    "REPRODUCE_V0.3.2.md",
    "pyproject.toml",
    "uv.lock",
)
CONFIG_FILES = (
    "configs/prompt_mappings.yaml",
    "configs/splits/eurosat_heldout_split.json",
    "configs/splits/eurosat_split.json",
    "configs/splits/oxford_iiit_pet_split.json",
    "configs/v0.3.0_bounded.yaml",
    "configs/v0.3.0_heldout_lock.yaml",
    "configs/v0.3.0_protocol_lock.yaml",
    "configs/v0.3.1_heldout_lock.yaml",
)
SCRIPT_FILES = (
    "scripts/audit_v03_bounded.py",
    "scripts/audit_v03_heldout.py",
    "scripts/bootstrap_clean_room.py",
    "scripts/build_v03_release_package.py",
    "scripts/encode_v03_heldout_pool.py",
    "scripts/run_v03_bounded_matrix.py",
    "scripts/run_v03_heldout.py",
)
TEST_FILES = ("tests/test_v03_protocol.py", "tests/test_v032_packaging.py")
TEXT_SUFFIXES = {".json", ".lock", ".md", ".py", ".toml", ".txt", ".yaml", ".yml"}
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lock", type=Path, default=Path("configs/v0.3.1_heldout_lock.yaml")
    )
    parser.add_argument(
        "--results-root", type=Path, default=RESULTS_ROOT
    )
    parser.add_argument("--pool-root", type=Path, default=POOL_ROOT)
    parser.add_argument(
        "--package-name", default="v0.3.2_heldout_cifar100_maintenance_2026-12-26"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--created-utc", default="2026-12-26T00:00:00Z")
    return parser.parse_args()


def canonical_manifest_hash(manifest: dict) -> str:
    body = dict(manifest)
    body["manifest_sha256"] = None
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_bytes(relative_path: str, data: bytes) -> bytes:
    suffix = Path(relative_path).suffix.lower()
    if suffix not in TEXT_SUFFIXES:
        return data
    text = data.decode("utf-8")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if relative_path.startswith("configs/") and suffix in {".json", ".yaml"}:
        return normalized.replace("\n", "\r\n").encode("utf-8")
    return normalized.encode("utf-8")


def _safe_source(path: Path, root: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlink forbidden in release package input: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing release package input: {path.relative_to(root)}")


def _directory_files(path: Path, root: Path) -> Iterable[Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing release package directory: {path.relative_to(root)}")
    for child in sorted(path.rglob("*")):
        if child.is_symlink():
            raise ValueError(f"Symlink forbidden in release package input: {child}")
        if not child.is_file():
            continue
        relative = child.relative_to(path)
        if any(part in EXCLUDED_PARTS for part in relative.parts):
            continue
        if child.suffix in EXCLUDED_SUFFIXES:
            continue
        yield child


def _add_input(inputs: dict[str, Path], source: Path, destination: str, root: Path) -> None:
    _safe_source(source, root)
    normalized = destination.replace("\\", "/")
    if normalized in inputs and inputs[normalized] != source:
        raise ValueError(f"Duplicate package destination: {normalized}")
    inputs[normalized] = source


def collect_source_inputs(root: Path) -> dict[str, Path]:
    """Return every regular source file shipped under ``src/rctta``."""

    source_root = root / "src" / "rctta"
    inputs: dict[str, Path] = {}
    for source in _directory_files(source_root, root):
        inputs[source.relative_to(root).as_posix()] = source
    return inputs


def collect_inputs(root: Path, lock: dict, results_root: Path, pool_root: Path) -> dict[str, Path]:
    inputs: dict[str, Path] = {}
    for relative in (*ROOT_FILES, *CONFIG_FILES, *SCRIPT_FILES, *TEST_FILES):
        _add_input(inputs, root / relative, relative, root)

    for relative in lock["provenance"]["code_files"]:
        _add_input(inputs, root / str(relative), str(relative), root)

    # Include the complete source package. The v0.3.1 archive only copied the
    # lock-listed provenance files, which omitted package metadata and runtime
    # modules such as ``src/rctta/__init__.py`` and ``src/rctta/protocol.py``.
    # That omission made clean-room lint and script replay depend on the source
    # checkout's editable install. Keep the lock-listed files authoritative for
    # receipt provenance while shipping every regular source file in the ZIP.
    for relative, source in collect_source_inputs(root).items():
        _add_input(inputs, source, relative, root)

    results_root = results_root if results_root.is_absolute() else root / results_root
    for source in _directory_files(results_root, root):
        _add_input(inputs, source, source.relative_to(root).as_posix(), root)

    pool_root = pool_root if pool_root.is_absolute() else root / pool_root
    for source in _directory_files(pool_root, root):
        relative = Path("pool_encodes/eurosat") / source.relative_to(pool_root)
        _add_input(inputs, source, relative.as_posix(), root)
    return dict(sorted(inputs.items()))


def _copy_normalized(source: Path, destination: Path, relative: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(_canonical_bytes(relative, source.read_bytes()))


def _review_text(lock: dict, audit: dict, package_name: str) -> str:
    maintenance = lock.get("maintenance", {})
    checks = audit.get("checks", [])
    passed = sum(item.get("status") == "pass" for item in checks)
    return (
        "# v0.3.2 maintenance review package\n\n"
        "This archive repairs the v0.3.0 held-out review package while keeping "
        "its evaluation evidence unchanged.\n\n"
        f"- Package name: `{package_name}`\n"
        f"- Source tag: `{maintenance.get('source_tag', 'v0.3.0')}`\n"
        f"- Source commit: `{maintenance.get('source_commit', 'unavailable')}`\n"
        f"- Maintenance lock SHA-256: `{lock['provenance']['lock_sha256']}`\n"
        f"- Maintenance code SHA-256: `{lock['provenance']['code_sha256']}`\n"
        f"- Receipt-generating commit: `{maintenance.get('receipt_generating_commit', 'unavailable')}`\n"
        f"- Receipts: `{audit.get('receipt_count', 0)}/{audit.get('expected_receipt_count', 0)}`\n"
        f"- Paired intervals: `{audit.get('paired_interval_count', 0)}`\n"
        f"- Held-out audit: `{passed}/{len(checks)}` checks passed with "
        f"`{len(audit.get('errors', []))}` errors\n\n"
        "The builder normalizes text line endings explicitly and includes the "
        "complete tracked v0.3 source package, CI workflow, and protocol test. "
        "The ZIP excludes raw "
        "datasets and model weights. Materialize CIFAR-100 separately and "
        "verify the SHA-256 recorded in the held-out lock.\n\n"
        "This is a provenance and packaging maintenance release. It does not "
        "claim a new model evaluation.\n"
    )


def verify_package(unpacked: Path, archive_path: Path, package_name: str) -> dict[str, object]:
    manifest_path = unpacked / "PACKAGE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_manifest = canonical_manifest_hash(manifest)
    if actual_manifest != manifest.get("manifest_sha256"):
        raise ValueError("PACKAGE_MANIFEST.json self-hash mismatch")

    expected: dict[str, tuple[int, str]] = {}
    root = unpacked.resolve()
    for item in manifest["files"]:
        relative = str(item["path"])
        path = (unpacked / relative).resolve()
        if not path.is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Missing or unsafe manifest file: {relative}")
        digest = file_sha256(path)
        size = path.stat().st_size
        if size != item["size"] or digest != item["sha256"]:
            raise ValueError(f"Manifest mismatch for {relative}")
        expected[f"{package_name}/{relative}"] = (size, digest)
    manifest_bytes = manifest_path.read_bytes()
    expected[f"{package_name}/PACKAGE_MANIFEST.json"] = (
        len(manifest_bytes),
        hashlib.sha256(manifest_bytes).hexdigest(),
    )

    seen: set[str] = set()
    with zipfile.ZipFile(archive_path, "r") as archive:
        for info in archive.infolist():
            name = info.filename
            if name in seen:
                raise ValueError(f"Duplicate ZIP entry: {name}")
            seen.add(name)
            path_parts = Path(name).parts
            mode = (info.external_attr >> 16) & 0o170000
            if (
                name.startswith("/")
                or "\\" in name
                or ":" in name
                or Path(name).is_absolute()
                or ".." in path_parts
                or mode == stat.S_IFLNK
            ):
                raise ValueError(f"Unsafe ZIP entry: {name}")
            if name.endswith("/"):
                continue
            if name not in expected:
                raise ValueError(f"Unexpected ZIP entry: {name}")
            data = archive.read(name)
            size, digest = expected[name]
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"ZIP entry mismatch: {name}")
    if len(seen) != len(expected):
        raise ValueError(f"ZIP entry count mismatch: {len(seen)} != {len(expected)}")
    return {
        "package_name": package_name,
        "zip_path": archive_path.as_posix(),
        "zip_size": archive_path.stat().st_size,
        "zip_sha256": file_sha256(archive_path),
        "manifest_sha256": actual_manifest,
        "file_count": len(manifest["files"]),
        "zip_entry_count": len(seen),
    }


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1].resolve()
    lock_path = args.lock if args.lock.is_absolute() else root / args.lock
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    results_root = args.results_root if args.results_root.is_absolute() else root / args.results_root
    pool_root = args.pool_root if args.pool_root.is_absolute() else root / args.pool_root
    lock = loaded_yaml(lock_path)
    verify_v03_heldout_lock(
        lock,
        root=root,
        lock_path=lock_path,
        parent_protocol_lock_path=root / "configs/v0.3.0_protocol_lock.yaml",
        config_path=root / "configs/v0.3.0_bounded.yaml",
    )

    audit_path = results_root / "heldout_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "pass":
        raise ValueError(f"Held-out audit must pass before packaging: {audit_path}")
    inputs = collect_inputs(root, lock, results_root, pool_root)

    output_dir.mkdir(parents=True, exist_ok=True)
    unpacked = output_dir / args.package_name
    archive_path = output_dir / f"{args.package_name}.zip"
    if unpacked.exists():
        shutil.rmtree(unpacked)
    unpacked.mkdir(parents=True, exist_ok=False)

    manifest_files: list[dict[str, object]] = []
    for relative, source in inputs.items():
        destination = unpacked / relative
        _copy_normalized(source, destination, relative)
        manifest_files.append(
            {
                "path": relative,
                "size": destination.stat().st_size,
                "sha256": file_sha256(destination),
            }
        )

    review_path = unpacked / "REVIEW_PACKAGE.md"
    review_path.write_text(_review_text(lock, audit, args.package_name), encoding="utf-8", newline="\n")
    manifest_files.append(
        {
            "path": "REVIEW_PACKAGE.md",
            "size": review_path.stat().st_size,
            "sha256": file_sha256(review_path),
        }
    )
    manifest_files.sort(key=lambda item: str(item["path"]))
    manifest = {
        "schema_version": 1,
        "package_name": args.package_name,
        "created_utc": args.created_utc,
        "purpose": "maintenance_repackage_v0.3_heldout_cifar100",
        "source_tag": lock.get("maintenance", {}).get("source_tag", "v0.3.0"),
        "source_commit": lock.get("maintenance", {}).get("source_commit"),
        "receipt_generating_commit": lock.get("maintenance", {}).get(
            "receipt_generating_commit"
        ),
        "heldout_lock_sha256": lock["provenance"]["lock_sha256"],
        "code_sha256": lock["provenance"]["code_sha256"],
        "files": manifest_files,
        "manifest_sha256": None,
    }
    manifest["manifest_sha256"] = canonical_manifest_hash(manifest)
    manifest_path = unpacked / "PACKAGE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    if archive_path.exists():
        archive_path.unlink()
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        members = [str(item["path"]) for item in manifest_files]
        members.append("PACKAGE_MANIFEST.json")
        for relative in sorted(members):
            info = zipfile.ZipInfo(f"{args.package_name}/{relative}", FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (unpacked / relative).read_bytes())

    summary = verify_package(unpacked, archive_path, args.package_name)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
