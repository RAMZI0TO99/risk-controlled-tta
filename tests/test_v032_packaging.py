from __future__ import annotations

from pathlib import Path

from scripts.build_v03_release_package import collect_source_inputs

ROOT = Path(__file__).parents[1]


def test_release_inputs_include_every_source_module() -> None:
    source_files = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "src" / "rctta").rglob("*.py")
        if "__pycache__" not in path.parts
    }
    packaged_files = set(collect_source_inputs(ROOT))
    assert source_files <= packaged_files
    assert "src/rctta/__init__.py" in packaged_files
    assert "src/rctta/protocol.py" in packaged_files
    assert "src/rctta/splits.py" in packaged_files
