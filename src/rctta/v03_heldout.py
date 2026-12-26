"""Fail-closed provenance checks for the v0.3 held-out protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .provenance import canonical_hash, code_sha256, file_sha256, lock_sha256
from .v03_protocol import validate_fixed_splits, validate_prompt_mapping


def heldout_lock_hash(lock: dict[str, Any]) -> str:
    """Return the canonical self-hash for the v0.3 held-out lock."""

    return lock_sha256(lock)


def verify_v03_heldout_lock(
    lock: dict[str, Any],
    *,
    root: str | Path,
    lock_path: str | Path,
    parent_protocol_lock_path: str | Path,
    config_path: str | Path,
) -> None:
    """Verify the v0.3 held-out lock and every input it binds."""

    root_path = Path(root).resolve()
    provenance = lock.get("provenance")
    if not isinstance(provenance, dict):
        raise TypeError("v0.3 held-out lock is missing provenance")
    if lock.get("status") not in {"prepared", "locked"}:
        raise ValueError("v0.3 held-out lock status must be prepared or locked")
    if lock.get("evaluation_phase") != "held_out":
        raise ValueError("v0.3 held-out lock must describe held-out evaluation")
    if provenance.get("lock_sha256") != heldout_lock_hash(lock):
        raise ValueError("v0.3 held-out lock self-hash does not match")

    parent_path = Path(parent_protocol_lock_path).resolve()
    expected_parent_path = root_path / str(lock["parent_protocol_lock"]["path"])
    if parent_path != expected_parent_path.resolve():
        raise ValueError("parent protocol lock path does not match the v0.3 held-out lock")
    parent_lock = _load_yaml(parent_path)
    if file_sha256(parent_path) != lock["parent_protocol_lock"]["file_sha256"]:
        raise ValueError("parent protocol lock file hash does not match")
    if lock_sha256(parent_lock) != lock["parent_protocol_lock"]["canonical_lock_sha256"]:
        raise ValueError("parent protocol lock canonical hash does not match")

    resolved_config = Path(config_path).resolve()
    expected_config_path = root_path / str(lock["provenance"]["config_path"])
    if resolved_config != expected_config_path.resolve():
        raise ValueError("held-out config path does not match the lock")
    if file_sha256(resolved_config) != provenance.get("config_file_sha256"):
        raise ValueError("held-out config file hash does not match")
    if canonical_hash(_load_yaml(resolved_config)) != provenance.get("config_sha256"):
        raise ValueError("held-out config canonical hash does not match")

    code_files = provenance.get("code_files")
    if not isinstance(code_files, list) or not code_files:
        raise ValueError("v0.3 held-out lock code_files is missing")
    if code_sha256(root_path, tuple(str(path) for path in code_files)) != provenance.get("code_sha256"):
        raise ValueError("v0.3 held-out protocol code hash does not match")

    for relative_path, expected_hash in provenance.get("split_manifests", {}).items():
        path = root_path / str(relative_path)
        if file_sha256(path) != expected_hash:
            raise ValueError(f"held-out split hash mismatch: {relative_path}")
    for relative_path, expected_hash in provenance.get("artifacts", {}).items():
        path = root_path / str(relative_path)
        if file_sha256(path) != expected_hash:
            raise ValueError(f"held-out artifact hash mismatch: {relative_path}")

    prompt_path = root_path / str(lock["prompt_mapping"]["path"])
    if file_sha256(prompt_path) != lock["prompt_mapping"]["sha256"]:
        raise ValueError("prompt mapping hash does not match the held-out lock")
    validate_prompt_mapping(prompt_path)
    validate_fixed_splits(
        root_path,
        list(lock["fixed_splits"]),
        stream_seeds=tuple(int(seed) for seed in lock["seeds"]),
    )

    heldout_manifest_path = root_path / str(lock["heldout"]["source_split_manifest"])
    heldout_manifest = _load_json(heldout_manifest_path)
    if heldout_manifest.get("dataset") != lock["datasets"][0]:
        raise ValueError("held-out split dataset does not match the lock")
    if int(heldout_manifest.get("heldout_count", -1)) != len(heldout_manifest.get("heldout_indices", [])):
        raise ValueError("held-out split count does not match its indices")
    if int(heldout_manifest.get("calibration_overlap_count", -1)) != 0:
        raise ValueError("held-out split overlaps source calibration")
    if int(heldout_manifest.get("development_target_overlap_count", -1)) != 0:
        raise ValueError("held-out split overlaps development target")


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"expected a non-empty YAML mapping at {path}")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    import json

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON mapping at {path}")
    return value
