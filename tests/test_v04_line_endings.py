from __future__ import annotations

from pathlib import Path

import pytest

from rctta.provenance import code_sha256, loaded_yaml, lock_sha256

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("scope", ["protocol", "heldout"])
def test_v04_protocol_code_files_are_lf_and_match_lock(scope: str) -> None:
    lock = loaded_yaml(ROOT / "configs" / f"v0.4.0_{scope}_lock.yaml")
    provenance = lock["provenance"]
    for relative_path in provenance["code_files"]:
        data = (ROOT / relative_path).read_bytes()
        assert b"\r\n" not in data, relative_path
        assert b"\r" not in data, relative_path
    assert code_sha256(ROOT, provenance["code_files"]) == provenance["code_sha256"]
    assert lock_sha256(lock) == provenance["lock_sha256"]
