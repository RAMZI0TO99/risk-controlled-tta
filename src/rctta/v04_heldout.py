"""Fail-closed provenance checks for the v0.4 held-out protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .protocol import load_manifest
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
    provenance = lock.get("provenance")
    if not isinstance(provenance, dict):
        raise TypeError("v0.4 held-out lock is missing provenance")
    if provenance.get("lock_sha256") != heldout_lock_hash(lock):
        raise ValueError("v0.4 held-out lock self-hash does not match")
    heldout = lock.get("heldout")
    if not isinstance(heldout, dict):
        raise TypeError("v0.4 held-out contract is missing")
    if heldout.get("evaluation_allowed") is not (lock["status"] == "locked"):
        raise ValueError("v0.4 held-out evaluation_allowed must be explicit and match status")
    if require_locked and lock["status"] != "locked":
        raise ValueError("v0.4 held-out evaluation is closed by the lock")

    parent = lock.get("parent_protocol_lock")
    if not isinstance(parent, dict):
        raise TypeError("v0.4 held-out lock is missing parent_protocol_lock")
    parent_path = _repo_path(root_path, parent["path"], "parent protocol lock")
    parent_lock = _load_yaml(parent_path)
    if file_sha256(parent_path) != parent.get("file_sha256"):
        raise ValueError("v0.4 held-out parent lock file hash does not match")
    if lock_sha256(parent_lock) != parent.get("canonical_lock_sha256"):
        raise ValueError("v0.4 held-out parent lock canonical hash does not match")

    config_path = _repo_path(root_path, provenance["config_path"], "held-out config")
    if file_sha256(config_path) != provenance.get("config_file_sha256"):
        raise ValueError("v0.4 held-out config file hash does not match")
    if canonical_hash(_load_yaml(config_path)) != provenance.get("config_sha256"):
        raise ValueError("v0.4 held-out config canonical hash does not match")

    code_files = provenance.get("code_files")
    if not isinstance(code_files, list) or not code_files:
        raise ValueError("v0.4 held-out code_files is missing")
    if "src/rctta/protocol.py" not in code_files:
        raise ValueError("v0.4 held-out prediction-change policy code is not bound")
    for relative_path in code_files:
        _repo_path(root_path, relative_path, "held-out code file")
    if code_sha256(root_path, tuple(str(path) for path in code_files)) != provenance.get("code_sha256"):
        raise ValueError("v0.4 held-out protocol code hash does not match")

    split_manifests = provenance.get("split_manifests")
    if not isinstance(split_manifests, dict) or not split_manifests:
        raise ValueError("v0.4 held-out split manifest hashes are missing")
    fixed_splits = lock.get("fixed_splits")
    if not isinstance(fixed_splits, list) or not fixed_splits:
        raise ValueError("v0.4 held-out fixed_splits are missing")
    for fixed_split in fixed_splits:
        if not isinstance(fixed_split, dict) or "path" not in fixed_split or "sha256" not in fixed_split:
            raise ValueError("v0.4 held-out fixed split entry is invalid")
        relative_path = str(fixed_split["path"])
        expected_hash = str(fixed_split["sha256"])
        if split_manifests.get(relative_path) != expected_hash:
            raise ValueError(f"v0.4 held-out fixed split hash is not bound: {relative_path}")
        split_path = _repo_path(root_path, relative_path, "held-out split manifest")
        if file_sha256(split_path) != expected_hash:
            raise ValueError(f"v0.4 held-out split hash mismatch: {relative_path}")
    for relative_path, expected_hash in split_manifests.items():
        split_path = _repo_path(root_path, relative_path, "held-out split manifest")
        if file_sha256(split_path) != expected_hash:
            raise ValueError(f"v0.4 held-out split hash mismatch: {relative_path}")
    artifacts = provenance.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("v0.4 held-out artifact hashes are missing")
    # The development lock points to the exact bootstrap that supplied the weights.
    ancestor = parent_lock["parent_protocol_lock"]
    ancestor_path = _repo_path(root_path, ancestor["path"], "bootstrap lock")
    if file_sha256(ancestor_path) != ancestor["file_sha256"]:
        raise ValueError("v0.4 held-out bootstrap lock file hash does not match")
    bootstrap = _load_yaml(ancestor_path)["bootstrap"]
    dependency = bootstrap["dependency_lock"]
    weights = [item for item in bootstrap["external_artifacts"] if item["id"] == "openclip_vit_b16_openai"]
    if len(weights) != 1 or provenance.get("model_checkpoint") != weights[0]["relative_path"]:
        raise ValueError("v0.4 held-out model checkpoint differs from the bootstrap")
    required = {
        **parent_lock["provenance"]["artifacts"],
        dependency["path"]: dependency["sha256"],
        weights[0]["relative_path"]: weights[0]["sha256"],
    }
    if artifacts != required:
        raise ValueError("v0.4 held-out artifact bindings differ from the bootstrap or parent")
    for relative_path, expected_hash in artifacts.items():
        artifact_path = _repo_path(root_path, relative_path, "held-out artifact")
        if not verify_external_inputs and relative_path != dependency["path"]:
            continue
        if file_sha256(artifact_path) != expected_hash:
            raise ValueError(f"v0.4 held-out artifact hash mismatch: {relative_path}")

    prompt_mapping = lock.get("prompt_mapping")
    if not isinstance(prompt_mapping, dict):
        raise TypeError("v0.4 held-out prompt mapping is missing")
    prompt_path = _repo_path(root_path, prompt_mapping["path"], "prompt mapping")
    if file_sha256(prompt_path) != prompt_mapping.get("sha256"):
        raise ValueError("v0.4 held-out prompt mapping hash does not match")
    validate_prompt_mapping(prompt_path)

    if tuple(int(seed) for seed in lock.get("seeds", [])) != (17, 23, 29, 31, 37):
        raise ValueError("v0.4 held-out seeds must be the locked five-seed protocol")
    if lock.get("datasets") != ["cifar100"]:
        raise ValueError("v0.4 held-out known dataset must be CIFAR-100")
    if lock.get("stream_orders") != ["random", "class_blocks", "dirichlet"]:
        raise ValueError("v0.4 held-out stream orders are incorrect")

    scenarios = heldout.get("scenarios")
    if scenarios != [
        "clean",
        "blur_s5",
        "noise_s5",
        "jpeg_s5",
        "low_light_s5",
    ]:
        raise ValueError("v0.4 held-out scenario contract is incorrect")
    if heldout.get("ood_sources") != ["eurosat", "oxford_iiit_pet", "cifar10"]:
        raise ValueError("v0.4 held-out OOD source contract is incorrect")
    if int(heldout.get("development_reservation_known_count", -1)) != 128:
        raise ValueError("v0.4 held-out development reservation count is incorrect")
    if int(heldout.get("ood_selection_seed_offset", -1)) != 1_000_000:
        raise ValueError("v0.4 held-out OOD selection offset is incorrect")
    if tuple(float(level) for level in heldout.get("ood_contamination_levels", [])) != (0.05, 0.1, 0.2):
        raise ValueError("v0.4 held-out OOD contamination levels are incorrect")
    target_count = int(heldout.get("target_count", -1))
    if target_count <= 0:
        raise ValueError("v0.4 held-out target count must be positive")
    manifest_path = _repo_path(root_path, heldout["source_split_manifest"], "held-out split manifest")
    manifest = load_manifest(manifest_path)
    if manifest.get("dataset") != "cifar100" or manifest.get("role") != "heldout_target":
        raise ValueError("v0.4 held-out split manifest has the wrong role")
    raw_indices = manifest.get("heldout_indices", [])
    if not isinstance(raw_indices, list):
        raise TypeError("v0.4 held-out split indices must be a list")
    try:
        indices = [int(index) for index in raw_indices]
    except (TypeError, ValueError) as error:
        raise ValueError("v0.4 held-out split indices must be integers") from error
    if len(set(indices)) != len(indices):
        raise ValueError("v0.4 held-out split contains duplicate indices")
    if int(manifest.get("heldout_count", -1)) != len(indices):
        raise ValueError("v0.4 held-out split count does not match its indices")
    if len(indices) != target_count:
        raise ValueError("v0.4 held-out split count does not match the lock target_count")
    parent_manifest_path = _repo_path(root_path, manifest["parent_manifest"], "held-out parent split manifest")
    parent_manifest = load_manifest(parent_manifest_path)
    label_count = int(parent_manifest.get("label_count", -1))
    if label_count <= 0 or any(index < 0 or index >= label_count for index in indices):
        raise ValueError("v0.4 held-out split contains an index outside the parent label range")
    if manifest.get("parent_manifest_sha256") != parent_manifest.get("manifest_sha256"):
        raise ValueError("v0.4 held-out split parent manifest hash does not match")
    if manifest.get("parent_file_sha256") != file_sha256(parent_manifest_path):
        raise ValueError("v0.4 held-out split parent file hash does not match")
    if manifest.get("labels_sha256") != parent_manifest.get("labels_sha256"):
        raise ValueError("v0.4 held-out split labels hash does not match the parent")
    calibration_indices = {int(index) for index in parent_manifest.get("calibration_indices", [])}
    development_target_indices = {int(index) for index in parent_manifest.get("target_indices", [])}
    calibration_overlap = len(set(indices).intersection(calibration_indices))
    development_target_overlap = len(set(indices).intersection(development_target_indices))
    if int(manifest.get("calibration_overlap_count", -1)) != calibration_overlap or calibration_overlap != 0:
        raise ValueError("v0.4 held-out split overlaps source calibration")
    if int(manifest.get("development_target_overlap_count", -1)) != development_target_overlap or development_target_overlap != 0:
        raise ValueError("v0.4 held-out split overlaps development target")

    pool_manifests = provenance.get("pool_manifests")
    if not isinstance(pool_manifests, dict) or not pool_manifests:
        raise ValueError("v0.4 held-out OOD pool manifest hashes are missing")
    pool_paths = heldout.get("ood_pool_manifests", [])
    if not isinstance(pool_paths, list) or not pool_paths:
        raise ValueError("v0.4 held-out OOD pool manifests are missing")
    for relative_path in pool_paths:
        expected_hash = pool_manifests.get(str(relative_path))
        if expected_hash is None:
            raise ValueError(f"v0.4 held-out OOD pool manifest is not hashed: {relative_path}")
        pool_path = _repo_path(root_path, relative_path, "held-out OOD pool manifest")
        if file_sha256(pool_path) != expected_hash:
            raise ValueError(f"v0.4 held-out OOD pool manifest hash mismatch: {relative_path}")
        verify_ood_manifest(
            pool_path,
            root=root_path,
            prompt_mapping_sha256=str(prompt_mapping["sha256"]),
            verify_sources=verify_external_inputs,
        )


def _repo_path(root: Path, relative_path: object, label: str) -> Path:
    raw = Path(str(relative_path))
    if raw.is_absolute():
        raise ValueError(f"{label} path must be repository-relative")
    resolved = (root / raw).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} path escapes the repository")
    return resolved


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"expected a non-empty YAML mapping at {path}")
    return value
