from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]


def test_v04_protocol_code_files_are_lf() -> None:
    lock_path = ROOT / "configs" / "v0.4.0_protocol_lock.yaml"
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    for relative_path in lock["provenance"]["code_files"]:
        data = (ROOT / relative_path).read_bytes()
        assert b"\r\n" not in data, relative_path
        assert b"\r" not in data, relative_path
