"""Fail-closed checks for the prepared v0.4 development contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .provenance import canonical_hash, file_sha256, lock_sha256
from .v03_protocol import validate_fixed_splits, validate_prompt_mapping
from .v04_acceptance import verify_acceptance
from .v04_ood import verify_ood_manifest


def v04_lock_hash(lock: dict[str, Any]) -> str:
    """Return the canonical self-hash for a v0.4 protocol lock."""

    return lock_sha256(lock)


def _contains_absolute_path(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_contains_absolute_path(key) or _contains_absolute_path(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_contains_absolute_path(item) for item in value)
    if isinstance(value, str):
        path = Path(value)
        return path.is_absolute() or (len(value) >= 2 and value[1] == ":" and value[0].isalpha())
    return False


def verify_v04_protocol_lock(
    lock: dict[str, Any],
    *,
    root: str | Path,
    lock_path: str | Path,
) -> None:
    """Verify the prepared v0.4 lock and its existing inputs."""

    root_path = Path(root).resolve()
    resolved_lock = Path(lock_path).resolve()
    if resolved_lock != root_path / "configs" / "v0.4.0_protocol_lock.yaml":
        raise ValueError("v0.4 lock path must be repository-relative")
    if lock.get("status") not in {"prepared", "locked"}:
        raise ValueError("v0.4 lock status must be prepared or locked")
    if lock.get("protocol_cycle") != "v0.4.0":
        raise ValueError("v0.4 lock protocol cycle is incorrect")
    if _contains_absolute_path(lock):
        raise ValueError("v0.4 lock contains an absolute path")
    provenance = lock.get("provenance")
    if not isinstance(provenance, dict):
        raise TypeError("v0.4 lock is missing provenance")
    if provenance.get("lock_sha256") != v04_lock_hash(lock):
        raise ValueError("v0.4 lock self-hash does not match")
    verify_acceptance(lock)
    if lock.get("evaluation_phase") != "development":
        raise ValueError("v0.4 development lock has the wrong phase")

    parent = lock.get("parent_protocol_lock")
    if not isinstance(parent, dict):
        raise TypeError("v0.4 lock is missing parent_protocol_lock")
    parent_path = root_path / str(parent["path"])
    parent_lock = _load_yaml(parent_path)
    if file_sha256(parent_path) != parent.get("file_sha256"):
        raise ValueError("v0.4 parent lock file hash does not match")
    if lock_sha256(parent_lock) != parent.get("canonical_lock_sha256"):
        raise ValueError("v0.4 parent lock canonical hash does not match")
    verify_bootstrap_inputs(provenance, parent_lock["bootstrap"])

    config_path = root_path / str(provenance["config_path"])
    if file_sha256(config_path) != provenance.get("config_file_sha256"):
        raise ValueError("v0.4 config file hash does not match")
    if canonical_hash(_load_yaml(config_path)) != provenance.get("config_sha256"):
        raise ValueError("v0.4 config canonical hash does not match")

    code_files = provenance.get("code_files")
    if not isinstance(code_files, list) or not code_files:
        raise ValueError("v0.4 code_files is missing")
    from .provenance import code_sha256

    if code_sha256(root_path, tuple(str(path) for path in code_files)) != provenance.get("code_sha256"):
        raise ValueError("v0.4 protocol code hash does not match")

    split_manifests = provenance.get("split_manifests")
    if not isinstance(split_manifests, dict) or not split_manifests:
        raise ValueError("v0.4 split_manifests is missing")
    for relative_path, expected_hash in split_manifests.items():
        if file_sha256(root_path / str(relative_path)) != expected_hash:
            raise ValueError(f"v0.4 split hash mismatch: {relative_path}")

    artifacts = provenance.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("v0.4 artifacts are missing")
    for relative_path, expected_hash in artifacts.items():
        path = (root_path / relative_path).resolve()
        if not path.is_relative_to(root_path) or file_sha256(path) != expected_hash:
            raise ValueError(f"v0.4 artifact hash mismatch: {relative_path}")

    pool_manifests = provenance.get("pool_manifests")
    if not isinstance(pool_manifests, dict) or not pool_manifests:
        raise ValueError("v0.4 pool_manifests are missing")

    prompt_mapping = lock.get("prompt_mapping")
    if not isinstance(prompt_mapping, dict):
        raise TypeError("v0.4 prompt_mapping is missing")
    prompt_path = root_path / str(prompt_mapping["path"])
    if file_sha256(prompt_path) != prompt_mapping.get("sha256"):
        raise ValueError("v0.4 prompt mapping hash does not match")
    validate_prompt_mapping(prompt_path)

    seeds = tuple(int(seed) for seed in lock.get("seeds", []))
    if seeds != (17, 23, 29, 31, 37):
        raise ValueError("v0.4 seeds must be the locked five-seed protocol")
    fixed_splits = lock.get("fixed_splits")
    if not isinstance(fixed_splits, list) or not fixed_splits:
        raise ValueError("v0.4 fixed_splits is missing")
    validate_fixed_splits(root_path, fixed_splits, stream_seeds=seeds)

    stream = lock.get("stream_contract")
    if not isinstance(stream, dict):
        raise TypeError("v0.4 stream_contract is missing")
    if stream.get("orders") != ["random", "class_blocks", "dirichlet"]:
        raise ValueError("v0.4 stream orders are incorrect")
    if lock.get("stream_orders") != stream["orders"] or lock.get("seeds") != stream.get("stream_seeds"):
        raise ValueError("v0.4 matrix scope differs from the stream contract")
    if float(stream.get("dirichlet_alpha")) != 0.3 or int(stream.get("dirichlet_num_slots")) != 20:
        raise ValueError("v0.4 Dirichlet contract is incorrect")
    if stream.get("ood_interleave") != "uniform":
        raise ValueError("v0.4 OOD interleave contract is incorrect")

    if lock.get("datasets") != ["cifar100"]:
        raise ValueError("v0.4 known dataset must be CIFAR-100")
    ood_sources = lock.get("ood_sources")
    if ood_sources != ["eurosat", "oxford_iiit_pet", "cifar10"]:
        raise ValueError("v0.4 OOD source contract is incorrect")
    development = lock.get("development")
    if not isinstance(development, dict):
        raise TypeError("v0.4 development contract is missing")
    manifest_paths = development.get("ood_pool_manifests")
    if not isinstance(manifest_paths, list) or not manifest_paths:
        raise ValueError("v0.4 OOD pool manifests are missing")
    prompt_sha = str(prompt_mapping["sha256"])
    for relative_path in manifest_paths:
        expected_hash = pool_manifests.get(str(relative_path))
        if expected_hash is None:
            raise ValueError(f"v0.4 OOD pool manifest is not hashed: {relative_path}")
        manifest_path = root_path / str(relative_path)
        if file_sha256(manifest_path) != expected_hash:
            raise ValueError(f"v0.4 OOD pool manifest hash mismatch: {relative_path}")
        verify_ood_manifest(
            manifest_path,
            root=root_path,
            prompt_mapping_sha256=prompt_sha,
            verify_sources=True,
        )


def verify_bootstrap_inputs(provenance: dict, bootstrap: dict) -> None:
    """Require both phases to bind the original dependency, model and data hashes."""
    dependency = bootstrap["dependency_lock"]
    required = {dependency["path"]: dependency["sha256"]}
    for item in bootstrap["external_artifacts"]:
        if item["id"] == "openclip_vit_b16_openai":
            if provenance.get("model_checkpoint") != item["relative_path"]:
                raise ValueError("v0.4 model checkpoint differs from the bootstrap")
        elif item["id"] != "cifar100_python_archive":
            continue
        required[item["relative_path"]] = item["sha256"]
    if len(required) != 3 or provenance.get("artifacts") != required:
        raise ValueError("v0.4 artifact bindings differ from the bootstrap")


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
