from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from rctta.provenance import code_sha256, file_sha256, lock_sha256
from scripts.bootstrap_clean_room import BootstrapError, _extract_tar, bootstrap

CODE_FILES = ("scripts/bootstrap_clean_room.py", "src/rctta/provenance.py")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _make_lock(workspace: Path, model: bytes, archive: bytes) -> dict:
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "src" / "rctta").mkdir(parents=True)
    source_root = Path(__file__).parents[1]
    (workspace / CODE_FILES[0]).write_bytes((source_root / CODE_FILES[0]).read_bytes())
    (workspace / CODE_FILES[1]).write_bytes((source_root / CODE_FILES[1]).read_bytes())
    (workspace / "uv.lock").write_bytes(b"test dependency lock\n")
    parent = workspace / "configs" / "final_protocol_lock.yaml"
    parent.parent.mkdir(parents=True)
    parent.write_text("parent: frozen\n", encoding="utf-8")
    split = workspace / "configs" / "toy_split.json"
    split.write_text('{"dataset": "toy", "manifest_sha256": "toy-manifest"}\n', encoding="utf-8")
    model_path = workspace / "input" / "open_clip_model.safetensors"
    archive_path = workspace / "input" / "cifar-10-python.tar.gz"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(model)
    archive_path.write_bytes(archive)
    lock = {
        "version": 3,
        "status": "development",
        "bootstrap": {
            "schema_version": 1,
            "dependency_lock": {
                "path": "uv.lock",
                "sha256": file_sha256(workspace / "uv.lock"),
            },
            "parent_protocol_lock": {
                "path": "configs/final_protocol_lock.yaml",
                "sha256": file_sha256(parent),
            },
            "fixed_splits": [
                {
                    "dataset": "toy",
                    "path": "configs/toy_split.json",
                    "sha256": file_sha256(split),
                }
            ],
            "external_artifacts": [
                {
                    "id": "model",
                    "source_filename": "open_clip_model.safetensors",
                    "relative_path": ".cache/model.safetensors",
                    "size_bytes": len(model),
                    "sha256": _sha256_bytes(model),
                },
                {
                    "id": "cifar",
                    "source_filename": "cifar-10-python.tar.gz",
                    "relative_path": "data/raw/cifar10/cifar-10-python.tar.gz",
                    "size_bytes": len(archive),
                    "sha256": _sha256_bytes(archive),
                    "extract": {
                        "relative_path": "data/raw/cifar10",
                        "required_members": ["cifar-10-batches-py/test_batch"],
                    },
                },
            ],
        },
        "provenance": {
            "schema_version": 1,
            "code_files": list(CODE_FILES),
            "code_sha256": code_sha256(workspace, CODE_FILES),
            "lock_sha256": None,
        },
    }
    lock["provenance"]["lock_sha256"] = lock_sha256(lock)
    return lock


def test_bootstrap_materializes_and_extracts_verified_inputs(tmp_path: Path) -> None:
    model = b"model-bytes"
    archive_path = tmp_path / "archive-source.tar.gz"
    _write_tar(archive_path, {"cifar-10-batches-py/test_batch": b"labels"})
    archive = archive_path.read_bytes()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    lock = _make_lock(workspace, model, archive)

    manifest = bootstrap(
        lock,
        workspace=workspace,
        input_dir=workspace / "input",
        allow_download=False,
    )

    assert manifest["status"] == "pass"
    assert manifest["protocol_lock_sha256"] == lock["provenance"]["lock_sha256"]
    assert (workspace / ".cache" / "model.safetensors").read_bytes() == model
    assert (
        workspace / "data" / "raw" / "cifar10" / "cifar-10-batches-py" / "test_batch"
    ).read_bytes() == b"labels"


def test_bootstrap_rejects_input_hash_mismatch(tmp_path: Path) -> None:
    model = b"expected-model"
    archive_path = tmp_path / "archive-source.tar.gz"
    _write_tar(archive_path, {"cifar-10-batches-py/test_batch": b"labels"})
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    lock = _make_lock(workspace, model, archive_path.read_bytes())
    (workspace / "input" / "open_clip_model.safetensors").write_bytes(b"wrong-model")

    with pytest.raises(BootstrapError, match="(size|SHA-256) mismatch"):
        bootstrap(lock, workspace=workspace, input_dir=workspace / "input")


def test_bootstrap_reports_missing_optional_artifact_without_materializing(tmp_path: Path) -> None:
    model = b"expected-model"
    archive_path = tmp_path / "archive-source.tar.gz"
    _write_tar(archive_path, {"cifar-10-batches-py/test_batch": b"labels"})
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    lock = _make_lock(workspace, model, archive_path.read_bytes())
    lock["bootstrap"]["external_artifacts"].append(
        {
            "id": "optional-cifar100",
            "required": False,
            "source_filename": "cifar-100-python.tar.gz",
            "relative_path": "data/raw/cifar100/cifar-100-python.tar.gz",
            "size_bytes": 4,
            "sha256": _sha256_bytes(b"data"),
        }
    )
    lock["provenance"]["lock_sha256"] = lock_sha256(lock)
    manifest = bootstrap(
        lock,
        workspace=workspace,
        input_dir=workspace / "input",
        allow_download=False,
    )
    optional = next(item for item in manifest["artifacts"] if item["id"] == "optional-cifar100")
    assert optional["source"] == "missing_optional"
    assert optional["required"] is False


def test_tar_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.tar.gz"
    _write_tar(archive_path, {"../escape.txt": b"blocked"})

    with pytest.raises(BootstrapError, match="unsafe tar member path"):
        _extract_tar(
            archive_path,
            {"relative_path": "data/raw/cifar10", "required_members": ["escape.txt"]},
            workspace=tmp_path,
        )
    assert not (tmp_path / "escape.txt").exists()
