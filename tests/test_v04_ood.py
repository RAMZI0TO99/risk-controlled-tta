from __future__ import annotations

import json
from pathlib import Path

import pytest

from rctta.provenance import file_sha256
from rctta.v04_ood import OOD_SOURCES, build_ood_manifest, verify_ood_manifest

ROOT = Path(__file__).parents[1]
MANIFEST_PATH = ROOT / "configs" / "ood_pools" / "v0.4.0_ood_sources.json"
ARTIFACT_ROOTS = (
    ROOT / "data" / "raw" / "eurosat",
    ROOT / "data" / "raw" / "oxford_iiit_pet",
    ROOT / "data" / "raw" / "cifar10",
)


@pytest.mark.skipif(
    not all(path.exists() for path in ARTIFACT_ROOTS),
    reason="v0.4 OOD source pools are not materialized in this checkout",
)
def test_v04_ood_manifest_replays_all_sources() -> None:
    prompt_sha = file_sha256(ROOT / "configs" / "prompt_mappings.yaml")
    verify_ood_manifest(
        MANIFEST_PATH,
        root=ROOT,
        prompt_mapping_sha256=prompt_sha,
        verify_sources=True,
    )
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert [entry["dataset"] for entry in payload["sources"]] == list(OOD_SOURCES)


def test_v04_ood_manifest_rejects_tampering(tmp_path: Path) -> None:
    payload = {
        "schema_version": 1,
        "protocol_cycle": "v0.4.0",
        "target_dataset": "cifar100",
        "known_split_manifest": "configs/splits/cifar100_split.json",
        "known_target_count": 3500,
        "sources": [],
        "selection_contract": {},
        "manifest_sha256": "bad",
    }
    path = tmp_path / "ood.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest hash mismatch"):
        verify_ood_manifest(
            path,
            root=ROOT,
            prompt_mapping_sha256="unused",
            verify_sources=False,
        )


def test_v04_ood_manifest_builder_requires_known_target_split(tmp_path: Path) -> None:
    missing_root = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        build_ood_manifest(
            missing_root,
            tmp_path / "ood.json",
            prompt_mapping_sha256="unused",
        )
