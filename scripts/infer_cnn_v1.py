from __future__ import annotations

from pathlib import Path

from ofec_research.cnn_v1 import run_inference_from_config
from ofec_research.config import load_app_config


def main() -> int:
    app = load_app_config(Path("configs/default.yaml"))
    out = run_inference_from_config(app.cnn_train)
    summary = out["summary"]
    print(f"summary_path: {out['summary_path']}")
    print(f"total_samples: {summary['total_samples']}")
    print(f"precision: {summary['precision']:.6f}")
    print(f"recall: {summary['recall']:.6f}")
    print(f"f1: {summary['f1']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
