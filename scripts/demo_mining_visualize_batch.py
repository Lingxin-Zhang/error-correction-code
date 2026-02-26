from __future__ import annotations

import argparse
from pathlib import Path

from ofec_research.visualization import visualize_mining_npz_directory


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch visualize mined failed samples.")
    parser.add_argument("--input-dir", default="artifacts/mining_failed_batch")
    parser.add_argument("--output-dir", default="artifacts/mining_failed_batch_viz")
    parser.add_argument("--scale", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    max_samples = None if int(args.max_samples) <= 0 else int(args.max_samples)
    result = visualize_mining_npz_directory(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        scale=int(args.scale),
        max_samples=max_samples,
    )
    print(f"total_samples: {result.total_samples}")
    print(f"index_csv: {result.index_csv_path}")
    print(f"summary_json: {result.summary_json_path}")
    if result.total_samples > 0:
        first = result.items[0]
        print(f"first_sample_id: {first['sample_id']}")
        print(f"first_summary_json: {first['summary_json']}")
        print(f"first_unresolved_png: {first['unresolved_png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
