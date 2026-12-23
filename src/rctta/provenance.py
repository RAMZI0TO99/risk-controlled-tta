"""Reproducibility provenance for locked evaluation runs."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import yaml


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def loaded_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Expected a non-empty YAML mapping at {path}")
    return value


def config_sha256(path: str | Path) -> str:
    return canonical_hash(loaded_yaml(path))


def code_sha256(root: str | Path, relative_paths: list[str] | tuple[str, ...]) -> str:
    root_path = Path(root)
    entries = []
    for relative_path in sorted(relative_paths):
        path = root_path / relative_path
        entries.append({"path": relative_path.replace("\\", "/"), "sha256": file_sha256(path)})
    return canonical_hash(entries)


def runtime_provenance() -> dict[str, str]:
    def package_version(*names: str) -> str:
        for name in names:
            try:
                return importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                continue
        return "unavailable"

    try:
        import torch

        torch_version = str(torch.__version__)
    except ImportError:
        torch_version = "unavailable"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "scikit_learn": package_version("scikit-learn"),
        "torch": torch_version,
        "open_clip": package_version("open_clip_torch", "open_clip"),
    }


def git_revision(root: str | Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(root),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


def git_dirty(root: str | Path) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=Path(root),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def lock_sha256(lock: dict[str, Any]) -> str:
    normalized = copy.deepcopy(lock)
    provenance = normalized.setdefault("provenance", {})
    provenance["lock_sha256"] = None
    return canonical_hash(normalized)


def verify_lock_provenance(
    lock: dict[str, Any], *, root: str | Path, config_path: str | Path
) -> None:
    provenance = lock.get("provenance")
    if not isinstance(provenance, dict):
        raise TypeError("evaluation lock is missing provenance")
    expected_lock = provenance.get("lock_sha256")
    if expected_lock != lock_sha256(lock):
        raise ValueError("evaluation lock self-hash does not match provenance.lock_sha256")
    expected_config = provenance.get("config_sha256")
    actual_config = config_sha256(config_path)
    if expected_config != actual_config:
        raise ValueError("pilot config hash does not match the evaluation lock")
    code_files = provenance.get("code_files")
    if not isinstance(code_files, list) or not code_files:
        raise ValueError("evaluation lock provenance.code_files is missing")
    expected_code = provenance.get("code_sha256")
    actual_code = code_sha256(root, tuple(str(path) for path in code_files))
    if expected_code != actual_code:
        raise ValueError("protocol code hash does not match the evaluation lock")
    split_manifests = provenance.get("split_manifests", {})
    if not isinstance(split_manifests, dict):
        raise TypeError("evaluation lock provenance.split_manifests is invalid")
    for relative_path, expected_hash in split_manifests.items():
        actual_hash = file_sha256(Path(root) / str(relative_path))
        if expected_hash != actual_hash:
            raise ValueError(f"split manifest hash does not match for {relative_path}")
    artifacts = provenance.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise TypeError("evaluation lock provenance.artifacts is invalid")
    for relative_path, expected_hash in artifacts.items():
        actual_hash = file_sha256(Path(root) / str(relative_path))
        if expected_hash != actual_hash:
            raise ValueError(f"artifact hash does not match for {relative_path}")


def receipt_provenance(
    *,
    lock: dict[str, Any],
    root: str | Path,
    config_path: str | Path,
) -> dict[str, Any]:
    provenance = lock["provenance"]
    split_manifests = dict(provenance.get("split_manifests", {}))
    resolved_root = Path(root).resolve()
    resolved_config = Path(config_path).resolve()
    try:
        relative_config_path = resolved_config.relative_to(resolved_root).as_posix()
    except ValueError:
        relative_config_path = Path(config_path).as_posix()
    payload: dict[str, Any] = {
        "schema_version": int(provenance.get("schema_version", 1)),
        "lock_sha256": provenance["lock_sha256"],
        "config_sha256": provenance["config_sha256"],
        "code_sha256": provenance["code_sha256"],
        "git_revision": git_revision(root),
        "git_dirty": git_dirty(root),
        "runtime": runtime_provenance(),
        "split_manifests": split_manifests,
        "artifacts": dict(provenance.get("artifacts", {})),
        "config_path": relative_config_path,
    }
    if "parent_lock_sha256" in provenance:
        payload["parent_lock_sha256"] = provenance["parent_lock_sha256"]
    return payload


def save_npz_with_hash(path: str | Path, arrays: dict[str, Any]) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np

    np.savez_compressed(output, **arrays)
    return file_sha256(output)
