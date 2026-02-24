from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OFEC research runner")
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config")
    p.add_argument("--dry-run", action="store_true", help="Only print config summary")
    return p


def main() -> int:
    args = build_parser().parse_args()
    cfg = load_config(args.config)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "decoder_type": cfg.decoder_type,
                    "iter_num": cfg.iter_num,
                    "snr_db": cfg.snr_db,
                    "esn0_db": cfg.esn0_db,
                    "seed": cfg.seed,
                    "device": cfg.device,
                }
            )
        )
        return 0
    # TODO: connect full simulation pipeline in later tasks.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

