"""Fail-closed provenance checks for the v0.4 held-out protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .provenance import canonical_hash, code_sha256, file_sha256, lock_sha256
from .v03_protocol import validate_prompt_mapping
from .v04_ood import verify_ood_manifest


def heldout_lock_hash(lock: dict[str, Any]) -> str:
    """Return the canonical self-hash for a v0.4 held-out lock."""

    return lock_sha256(lock)


def verify_v04_heldout_lock(
    lock: dict[str, Any],
    *,
    root: str | Path,
    lock_path: str | Path,
    require_locked: bool = False,
    verify_external_inputs: bool = True,
) -> None:
    """Verify the v0.4 held-out lock and all bound inputs.

    A prepared lock can be inspected with ``require_locked=False``. Actual
    held-out execution must set ``require_locked=True`` and requires the
    explicit evaluation permission in the lock.
    """

    root_path = Path(root).resolve()
    resolved_lock = Path(lock_path).resolve()
    if resolved_lock != root_path / "configs" / "v0.4.0_heldout_lock.yaml":
        raise ValueError("v0.4 held-out lock path must be repository-relative")
    if lock.get("status") not in {"prepared", "locked"}:
        raise ValueError("v0.4 held-out lock status must be prepared or locked")
    if lock.get("evaluation_phase") != "held_out":
        raise ValueError("v0.4 held-out lock must describe held-out evaluation")
    if lock.get("protocol_cycle") != "v0.4.0":
        raise ValueError("v0.4 held-out lock protocol cycle is incorrect")
    if lock.get("provenance", {}).get("lock_sha256") != heldout_lock_hash(lock):
        raise ValueError("v0.4 held-out lock self-hash does not match")
    if require_locked and (
        lock.get("status") != "locked" or lock.get("heldout", {}).get("evaluation_allowed") is not True
    ):
        raise ValueError("v0.4 held-out evaluation is closed by the lock")

    provenance = lock.get("provenance")
    if not isinstance(provenance, dict):
        raise TypeError("v0.4 held-out lock is missing provenance")
    parent = lock.get("parent_protocol_lock")
    if not isinstance(parent, dict):
        raise TypeError("v0.4 held-out lock is missing parent_protocol_lock")
    parent_path = root_path / str(parent["path"])
    parent_lock = _load_yaml(parent_path)
    if file_sha256(parent_path) != parent.get("file_sha256"):
        raise ValueError("v0.4 held-out parent lock file hash does not match")
    if lock_sha256(parent_lock) != parent.get("canonical_lock_sha256"):
        raise ValueError("v0.4 held-out parent lock canonical hash does not match")

    config_path = root_path / str(provenance["config_path"])
    if file_sha256(config_path) != provenance.get("config_file_sha256"):
        raise ValueError("v0.4 held-out config file hash does not match")
    if canonical_hash(_load_yaml(config_path)) != provenance.get("config_sha256"):
        raise ValueError("v0.4 held-out config canonical hash does not match")

    code_files = provenance.get("code_files")
    if not isinstance(code_files, list) or not code_files:
        raise ValueError("v0.4 held-out code_files is missing")
    if code_sha256(root_path, tuple(str(path) for path in code_files)) != provenance.get("code_sha256"):
        raise ValueError("v0.4 held-out protocol code hash does not match")

    for relative_path, expected_hash in provenance.get("split_manifests", {}).items():
        if file_sha256(root_path / str(relative_path)) != expected_hash:
            raise ValueError(f"v0.4 held-out split hash mismatch: {relative_path}")
    if verify_external_inputs:
        for relative_path, expected_hash in provenance.get("artifacts", {}).items():
            if file_sha256(root_path / str(relative_path)) != expected_hash:
                raise ValueError(f"v0.4 held-out artifact hash mismatch: {relative_path}")

    prompt_mapping = lock.get("prompt_mapping")
    if not isinstance(prompt_mapping, dict):
        raise TypeError("v0.4 held-out prompt mapping is missing")
    prompt_path = root_path / str(prompt_mapping["path"])
    if file_sha256(prompt_path) != prompt_mapping.get("sha256"):
        raise ValueError("v0.4 held-out prompt mapping hash does not match")
    validate_prompt_mapping(prompt_path)

    if tuple(int(seed) for seed in lock.get("seeds", [])) != (17, 23, 29, 31, 37):
        raise ValueError("v0.4 held-out seeds must be the locked five-seed protocol")
    if lock.get("datasets") != ["cifar100"]:
        raise ValueError("v0.4 held-out known dataset must be CIFAR-100")
    if lock.get("stream_orders") != ["random", "class_blocks", "dirichlet"]:
        raise ValueError("v0.4 held-out stream orders are incorrect")

    heldout = lock.get("heldout")
    if not isinstance(heldout, dict):
        raise TypeError("v0.4 held-out contract is missing")
    scenarios = heldout.get("scenarios")
    if scenarios != [
        "clean",
        "blur_s5",
        "noise_s5",
        "jpeg_s5",
        "low_light_s5",
        "ood_05",
        "ood_10",
        "ood_20",
    ]:
        raise ValueError("v0.4 held-out scenario contract is incorrect")
    if heldout.get("ood_sources") != ["eurosat", "oxford_iiit_pet", "cifar10"]:
        raise ValueError("v0.4 held-out OOD source contract is incorrect")
    if int(heldout.get("development_reservation_known_count", -1)) != 128:
        raise ValueError("v0.4 held-out development reservation count is incorrect")
    if int(heldout.get("ood_selection_seed_offset", -1)) != 1_000_000:
        raise ValueError("v0.4 held-out OOD selection offset is incorrect")
    if heldout.get("evaluation_allowed") not in {False, True}:
        raise ValueError("v0.4 held-out evaluation_allowed must be explicit")

    manifest_path = root_path / str(heldout["source_split_manifest"])
    manifest = _load_json(manifest_path)
    if manifest.get("dataset") != "cifar100" or manifest.get("role") != "heldout_target":
        raise ValueError("v0.4 held-out split manifest has the wrong role")
    indices = manifest.get("heldout_indices", [])
    if int(manifest.get("heldout_count", -1)) != len(indices):
        raise ValueError("v0.4 held-out split count does not match its indices")
    if int(manifest.get("calibration_overlap_count", -1)) != 0:
        raise ValueError("v0.4 held-out split overlaps source calibration")
    if int(manifest.get("development_target_overlap_count", -1)) != 0:
        raise ValueError("v0.4 held-out split overlaps development target")
    parent_manifest_path = root_path / str(manifest["parent_manifest"])
    parent_manifest = _load_json(parent_manifest_path)
    if manifest.get("parent_manifest_sha256") != parent_manifest.get("manifest_sha256"):
        raise ValueError("v0.4 held-out split parent manifest hash does not match")

    pool_manifests = provenance.get("pool_manifests", {})
    for relative_path in heldout.get("ood_pool_manifests", []):
        expected_hash = pool_manifests.get(str(relative_path))
        if expected_hash is None:
            raise ValueError(f"v0.4 held-out OOD pool manifest is not hashed: {relative_path}")
        pool_path = root_path / str(relative_path)
        if file_sha256(pool_path) != expected_hash:
            raise ValueError(f"v0.4 held-out OOD pool manifest hash mismatch: {relative_path}")
        verify_ood_manifest(
            pool_path,
            root=root_path,
            prompt_mapping_sha256=str(prompt_mapping["sha256"]),
            verify_sources=verify_external_inputs,
        )


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"expected a non-empty YAML mapping at {path}")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON mapping at {path}")
    return value
