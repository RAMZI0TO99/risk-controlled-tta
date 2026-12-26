from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rctta.v04_protocol import verify_v04_protocol_lock
from tests._artifact_guards import v04_source_artifacts_materialized

ROOT = Path(__file__).parents[1]
LOCK_PATH = ROOT / "configs" / "v0.4.0_protocol_lock.yaml"
@pytest.mark.skipif(
    not LOCK_PATH.is_file() or not v04_source_artifacts_materialized(ROOT),
    reason="v0.4 lock or source replay datasets are not materialized",
)
def test_v04_prepared_lock_is_fail_closed_and_self_consistent() -> None:
    lock = yaml.safe_load(LOCK_PATH.read_text(encoding="utf-8"))
    verify_v04_protocol_lock(lock, root=ROOT, lock_path=LOCK_PATH)


@pytest.mark.skipif(
    not LOCK_PATH.is_file() or not v04_source_artifacts_materialized(ROOT),
    reason="v0.4 lock or source replay datasets are not materialized",
)
def test_v04_lock_rejects_absolute_paths() -> None:
    lock = yaml.safe_load(LOCK_PATH.read_text(encoding="utf-8"))
    lock["fixed_splits"][0]["path"] = "D:/outside/split.json"
    with pytest.raises(ValueError, match="absolute path"):
        verify_v04_protocol_lock(lock, root=ROOT, lock_path=LOCK_PATH)
