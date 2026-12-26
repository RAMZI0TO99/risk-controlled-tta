"""Build the v0.4 OOD source-pool provenance manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from rctta.provenance import file_sha256
from rctta.v04_ood import build_ood_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("configs/ood_pools/v0.4.0_ood_sources.json"))
    parser.add_argument("--prompt-mapping", type=Path, default=Path("configs/prompt_mappings.yaml"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).parents[1]
    prompt_path = args.prompt_mapping if args.prompt_mapping.is_absolute() else root / args.prompt_mapping
    output = args.output if args.output.is_absolute() else root / args.output
    manifest_sha = build_ood_manifest(
        root,
        output,
        prompt_mapping_sha256=file_sha256(prompt_path),
    )
    print(f"wrote {output} file_sha256={manifest_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
