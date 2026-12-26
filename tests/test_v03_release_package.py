from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from rctta.provenance import file_sha256

_BUILDER_PATH = Path(__file__).parents[1] / "scripts" / "build_v03_release_package.py"
_BUILDER_SPEC = importlib.util.spec_from_file_location("build_v03_release_package", _BUILDER_PATH)
if _BUILDER_SPEC is None or _BUILDER_SPEC.loader is None:
    raise RuntimeError(f"Could not load package builder from {_BUILDER_PATH}")
_BUILDER = importlib.util.module_from_spec(_BUILDER_SPEC)
_BUILDER_SPEC.loader.exec_module(_BUILDER)
_canonical_bytes = _BUILDER._canonical_bytes
canonical_manifest_hash = _BUILDER.canonical_manifest_hash
verify_package = _BUILDER.verify_package


def _write_minimal_package(root: Path, package_name: str) -> tuple[Path, Path]:
    unpacked = root / package_name
    unpacked.mkdir()
    document = unpacked / "README.md"
    document.write_bytes(b"package\n")
    manifest = {
        "schema_version": 1,
        "package_name": package_name,
        "files": [
            {
                "path": "README.md",
                "size": document.stat().st_size,
                "sha256": file_sha256(document),
            }
        ],
        "manifest_sha256": None,
    }
    manifest["manifest_sha256"] = canonical_manifest_hash(manifest)
    (unpacked / "PACKAGE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    archive_path = root / f"{package_name}.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in ("PACKAGE_MANIFEST.json", "README.md"):
            archive.write(unpacked / relative, f"{package_name}/{relative}")
    return unpacked, archive_path


def test_canonical_bytes_enforces_repository_line_endings() -> None:
    assert _canonical_bytes("src/rctta/example.py", b"a\r\nb\r\n") == b"a\nb\n"
    assert _canonical_bytes("README.md", b"a\nb\r\n") == b"a\nb\n"
    assert _canonical_bytes("configs/example.yaml", b"a\nb\r\n") == b"a\r\nb\r\n"
    assert _canonical_bytes("configs/example.json", b"{\r\n}\n") == b"{\r\n}\r\n"
    assert _canonical_bytes("results/example.json", b"{\r\n}\n") == b"{\n}\n"


def test_manifest_self_hash_is_stable() -> None:
    manifest = {
        "schema_version": 1,
        "package_name": "example",
        "files": [],
        "manifest_sha256": None,
    }
    digest = canonical_manifest_hash(manifest)
    manifest["manifest_sha256"] = digest
    assert canonical_manifest_hash(manifest) == digest


def test_verify_package_accepts_matching_manifest_and_zip(tmp_path: Path) -> None:
    unpacked, archive_path = _write_minimal_package(tmp_path, "example")
    result = verify_package(unpacked, archive_path, "example")
    assert result["manifest_sha256"] == json.loads(
        (unpacked / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8")
    )["manifest_sha256"]
    assert result["file_count"] == 1
    assert result["zip_entry_count"] == 2


def test_verify_package_rejects_unsafe_zip_path(tmp_path: Path) -> None:
    unpacked, archive_path = _write_minimal_package(tmp_path, "example")
    with zipfile.ZipFile(archive_path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("example/../escape.txt", b"unsafe")
    with pytest.raises(ValueError, match="Unsafe ZIP entry"):
        verify_package(unpacked, archive_path, "example")
