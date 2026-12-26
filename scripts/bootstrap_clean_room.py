"""Materialize and verify external inputs for the v0.3 clean-room protocol."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.request import Request, urlopen

from rctta.provenance import code_sha256, file_sha256, loaded_yaml, lock_sha256
from rctta.v03_protocol import validate_fixed_splits, validate_prompt_mapping


class BootstrapError(RuntimeError):
    """Raised when a clean-room input cannot be verified or materialized."""


def _safe_relative_path(root: Path, relative: str, *, label: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        raise BootstrapError(f"{label} must be a relative path without '..': {relative}")
    resolved_root = root.resolve()
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise BootstrapError(f"{label} escapes the workspace: {relative}")
    return resolved


def _safe_tar_member_path(root: Path, member_name: str) -> Path:
    posix_path = PurePosixPath(member_name)
    if posix_path.is_absolute() or any(part in {"", ".", ".."} for part in posix_path.parts):
        raise BootstrapError(f"unsafe tar member path: {member_name}")
    return _safe_relative_path(root, posix_path.as_posix(), label="tar member")


def _verify_file(path: Path, artifact: dict[str, Any], *, label: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise BootstrapError(f"{label} is missing or is not a regular file: {path}")
    expected_size = int(artifact["size_bytes"])
    expected_sha = str(artifact["sha256"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise BootstrapError(f"{label} size mismatch: expected {expected_size}, got {actual_size}")
    actual_sha = file_sha256(path)
    if actual_sha != expected_sha:
        raise BootstrapError(f"{label} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
    return actual_sha


def _find_input(input_dir: Path, artifact: dict[str, Any]) -> Path | None:
    source_relative = artifact.get("source_relative_path")
    if source_relative:
        candidate = _safe_relative_path(input_dir, str(source_relative), label="source path")
        return candidate if candidate.is_file() else None
    source_filename = str(
        artifact.get("source_filename", Path(str(artifact["relative_path"])).name)
    )
    matches = sorted(
        path
        for path in input_dir.rglob(source_filename)
        if path.is_file() and not path.is_symlink()
    )
    if len(matches) > 1:
        raise BootstrapError(
            f"multiple input files match {source_filename} under {input_dir}: {matches}"
        )
    return matches[0] if matches else None


def _download_artifact(
    artifact: dict[str, Any], *, cache_dir: Path, timeout_seconds: int = 120
) -> Path:
    urls = artifact.get("urls")
    if not isinstance(urls, list) or not urls:
        raise BootstrapError(f"artifact {artifact.get('id')} has no download URLs")
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = str(artifact.get("source_filename", Path(str(artifact["relative_path"])).name))
    final_path = cache_dir / filename
    if final_path.is_file():
        try:
            _verify_file(final_path, artifact, label=f"cached artifact {filename}")
            return final_path
        except BootstrapError:
            pass

    errors: list[str] = []
    for index, url in enumerate(urls):
        temporary_path: Path | None = None
        try:
            request = Request(
                str(url), headers={"User-Agent": "risk-controlled-tta-v0.3-bootstrap"}
            )
            with (
                urlopen(request, timeout=timeout_seconds) as response,
                tempfile.NamedTemporaryFile(
                    mode="wb",
                    prefix=f"{artifact['id']}-{index}-",
                    suffix=".part",
                    dir=cache_dir,
                    delete=False,
                ) as temporary,
            ):
                temporary_path = Path(temporary.name)
                expected_size = int(artifact["size_bytes"])
                total_size = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total_size += len(chunk)
                    if total_size > expected_size:
                        raise BootstrapError(
                            f"downloaded artifact exceeds locked size {expected_size} bytes"
                        )
                    temporary.write(chunk)
            _verify_file(temporary_path, artifact, label=f"downloaded artifact {url}")
            temporary_path.replace(final_path)
            return final_path
        except (BootstrapError, OSError) as error:
            errors.append(f"{url}: {error}")
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    raise BootstrapError("all artifact downloads failed: " + " | ".join(errors))


def _materialize(source: Path, target: Path, *, mode: str) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise BootstrapError(f"refusing to overwrite existing unverified target: {target}")
    if mode == "hardlink":
        try:
            os.link(source, target)
        except OSError as error:
            raise BootstrapError(f"hardlink failed for {target}: {error}") from error
    else:
        shutil.copyfile(source, target)
    return mode


def _extract_tar(
    archive_path: Path, extraction: dict[str, Any], *, workspace: Path
) -> dict[str, Any]:
    relative_root = str(extraction["relative_path"])
    output_root = _safe_relative_path(workspace, relative_root, label="extraction path")
    required_members = [str(item) for item in extraction.get("required_members", [])]
    required_paths = [_safe_tar_member_path(output_root, item) for item in required_members]
    created_root = not output_root.exists()
    if output_root.exists():
        if all(path.is_file() for path in required_paths):
            return {
                "status": "already_present",
                "relative_path": relative_root,
                "members": required_members,
            }
        existing_entries = [
            path for path in output_root.iterdir() if path.name != archive_path.name
        ]
        if existing_entries:
            raise BootstrapError(
                f"partial extraction exists at {output_root}; remove it or complete the required members"
            )

    output_root.mkdir(parents=True, exist_ok=True)
    seen_members: set[str] = set()
    created_paths: list[Path] = []
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive.getmembers():
                raw_name = member.name.rstrip("/")
                name = PurePosixPath(raw_name).as_posix()
                if raw_name != name or name in {"", "."}:
                    raise BootstrapError(f"unsafe tar member name: {member.name}")
                destination = _safe_tar_member_path(output_root, name)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    seen_members.add(name.rstrip("/"))
                    continue
                if not member.isreg():
                    raise BootstrapError(f"unsupported non-regular tar member: {member.name}")
                source = archive.extractfile(member)
                if source is None:
                    raise BootstrapError(f"cannot read tar member: {member.name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                created_paths.append(destination)
                seen_members.add(name)
    except Exception:
        for path in reversed(created_paths):
            path.unlink(missing_ok=True)
        if created_root:
            shutil.rmtree(output_root, ignore_errors=True)
        raise

    missing = sorted(set(required_members) - seen_members)
    if missing:
        for path in reversed(created_paths):
            path.unlink(missing_ok=True)
        if created_root:
            shutil.rmtree(output_root, ignore_errors=True)
        raise BootstrapError(f"tar archive is missing required members: {missing}")
    return {"status": "extracted", "relative_path": relative_root, "members": required_members}


def _verify_lock(lock: dict[str, Any], *, workspace: Path) -> str:
    provenance = lock.get("provenance")
    if not isinstance(provenance, dict):
        raise BootstrapError("v0.3 protocol lock is missing provenance")
    expected_lock = provenance.get("lock_sha256")
    actual_lock = lock_sha256(lock)
    if expected_lock != actual_lock:
        raise BootstrapError(
            f"protocol lock self-hash mismatch: expected {expected_lock}, got {actual_lock}"
        )
    code_files = provenance.get("code_files")
    expected_code = provenance.get("code_sha256")
    if not isinstance(code_files, list) or not isinstance(expected_code, str):
        raise BootstrapError("v0.3 protocol lock is missing code provenance")
    actual_code = code_sha256(workspace, tuple(str(path) for path in code_files))
    if expected_code != actual_code:
        raise BootstrapError(
            f"protocol code hash mismatch: expected {expected_code}, got {actual_code}"
        )
    return str(expected_lock)


def bootstrap(
    lock: dict[str, Any],
    *,
    workspace: Path,
    input_dir: Path | None = None,
    cache_dir: Path | None = None,
    allow_download: bool = False,
    copy_mode: str = "copy",
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    workspace = workspace.resolve()
    lock_hash = _verify_lock(lock, workspace=workspace)
    bootstrap_config = lock.get("bootstrap")
    if not isinstance(bootstrap_config, dict):
        raise BootstrapError("v0.3 protocol lock is missing bootstrap configuration")

    dependency = bootstrap_config.get("dependency_lock")
    if not isinstance(dependency, dict):
        raise BootstrapError("bootstrap dependency_lock is missing")
    dependency_path = _safe_relative_path(
        workspace, str(dependency["path"]), label="dependency lock"
    )
    if file_sha256(dependency_path) != str(dependency["sha256"]):
        raise BootstrapError(f"dependency lock hash mismatch: {dependency_path}")

    prompt_mapping = bootstrap_config.get("prompt_mapping")
    if isinstance(prompt_mapping, dict):
        prompt_path = _safe_relative_path(
            workspace, str(prompt_mapping["path"]), label="prompt mapping"
        )
        if file_sha256(prompt_path) != str(prompt_mapping["sha256"]):
            raise BootstrapError(f"prompt mapping hash mismatch: {prompt_path}")
        try:
            validate_prompt_mapping(prompt_path)
        except (OSError, TypeError, ValueError) as error:
            raise BootstrapError(f"invalid prompt mapping: {error}") from error

    fixed_splits = bootstrap_config.get("fixed_splits", [])
    if not isinstance(fixed_splits, list) or not fixed_splits:
        raise BootstrapError("bootstrap fixed_splits is empty")
    stream_contract = lock.get("protocol", {}).get("stream_contract", {})
    configured_seeds = stream_contract.get("stream_seeds", [17])
    try:
        stream_seeds = tuple(int(seed) for seed in configured_seeds)
    except (TypeError, ValueError) as error:
        raise BootstrapError("stream_contract.stream_seeds must contain integers") from error
    try:
        split_results = validate_fixed_splits(
            workspace,
            fixed_splits,
            stream_seeds=stream_seeds,
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise BootstrapError(f"invalid fixed split contract: {error}") from error

    evaluation_config = bootstrap_config.get("evaluation_config")
    if isinstance(evaluation_config, dict):
        evaluation_path = _safe_relative_path(
            workspace, str(evaluation_config["path"]), label="evaluation config"
        )
        if file_sha256(evaluation_path) != str(evaluation_config["sha256"]):
            raise BootstrapError(f"evaluation config hash mismatch: {evaluation_path}")

    parent = bootstrap_config.get("parent_protocol_lock")
    if isinstance(parent, dict):
        parent_path = _safe_relative_path(
            workspace, str(parent["path"]), label="parent protocol lock"
        )
        if file_sha256(parent_path) != str(parent["sha256"]):
            raise BootstrapError(f"parent protocol lock hash mismatch: {parent_path}")

    input_root = None
    if input_dir is not None:
        input_root = (input_dir if input_dir.is_absolute() else workspace / input_dir).resolve()
    if cache_dir is None:
        effective_cache = (workspace / ".cache" / "v0.3_bootstrap").resolve()
    else:
        effective_cache = (
            cache_dir if cache_dir.is_absolute() else workspace / cache_dir
        ).resolve()
    results: list[dict[str, Any]] = []
    artifacts = bootstrap_config.get("external_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise BootstrapError("bootstrap external_artifacts is empty")

    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise BootstrapError("every external artifact entry must be a mapping")
        artifact_id = str(artifact["id"])
        required = bool(artifact.get("required", True))
        target_relative = str(artifact["relative_path"])
        target = _safe_relative_path(workspace, target_relative, label=f"artifact {artifact_id}")
        source_kind = "workspace"
        missing_optional = False
        if target.is_file():
            _verify_file(target, artifact, label=f"artifact {artifact_id}")
        else:
            source: Path | None = None
            if input_root is not None:
                source = _find_input(input_root, artifact)
                if source is not None:
                    _verify_file(source, artifact, label=f"input artifact {artifact_id}")
                    source_kind = "input_dir"
            if source is None and allow_download:
                source = _download_artifact(artifact, cache_dir=effective_cache)
                source_kind = "download"
            if source is None:
                if required:
                    raise BootstrapError(
                        f"artifact {artifact_id} is missing at {target_relative}; provide --input-dir or --download"
                    )
                missing_optional = True
                source_kind = "missing_optional"
            else:
                mode_used = _materialize(source, target, mode=copy_mode)
                _verify_file(target, artifact, label=f"materialized artifact {artifact_id}")
                source_kind = f"{source_kind}:{mode_used}"

        extraction_result = None
        extraction = artifact.get("extract")
        if isinstance(extraction, dict) and not missing_optional:
            extraction_result = _extract_tar(target, extraction, workspace=workspace)
        result = {
            "id": artifact_id,
            "required": required,
            "relative_path": target_relative,
            "size_bytes": int(artifact["size_bytes"]),
            "sha256": str(artifact["sha256"]),
            "source": source_kind,
        }
        if extraction_result is not None:
            result["extraction"] = extraction_result
        results.append(result)

    manifest = {
        "schema_version": 1,
        "status": "pass",
        "created_utc": datetime.now(UTC).isoformat(),
        "protocol_lock_sha256": lock_hash,
        "dependency_lock": {
            "path": str(dependency["path"]).replace("\\", "/"),
            "sha256": str(dependency["sha256"]),
        },
        "fixed_splits": split_results,
        "artifacts": results,
    }
    if isinstance(evaluation_config, dict):
        manifest["evaluation_config"] = {
            "path": str(evaluation_config["path"]).replace("\\", "/"),
            "sha256": str(evaluation_config["sha256"]),
        }
    if isinstance(prompt_mapping, dict):
        manifest["prompt_mapping"] = {
            "path": str(prompt_mapping["path"]).replace("\\", "/"),
            "sha256": str(prompt_mapping["sha256"]),
        }
    if manifest_path is None:
        manifest_path = workspace / ".cache" / "v0.3_bootstrap" / "bootstrap_manifest.json"
    else:
        manifest_path = _safe_relative_path(workspace, str(manifest_path), label="manifest output")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("configs/v0.3.0_protocol_lock.yaml"))
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/v0.3_bootstrap"))
    parser.add_argument("--download", action="store_true", help="download missing pinned artifacts")
    parser.add_argument("--copy-mode", choices=("copy", "hardlink"), default="copy")
    parser.add_argument("--manifest", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    workspace = args.workspace.resolve()
    lock_path = _safe_relative_path(workspace, str(args.lock), label="protocol lock")
    try:
        lock = loaded_yaml(lock_path)
        manifest = bootstrap(
            lock,
            workspace=workspace,
            input_dir=args.input_dir,
            cache_dir=args.cache_dir,
            allow_download=bool(args.download),
            copy_mode=str(args.copy_mode),
            manifest_path=args.manifest,
        )
    except (BootstrapError, KeyError, OSError, TypeError, ValueError) as error:
        print(json.dumps({"status": "fail", "error": str(error)}, indent=2))
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
