"""Command-line smoke entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a risk-controlled TTA configuration")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    summary = {
        "project": config["project"]["name"],
        "model": config["model"]["name"],
        "datasets": config["datasets"]["pilot"],
        "stream_orders": config["stream"]["orders"],
        "adaptation": config["adaptation"]["method"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

