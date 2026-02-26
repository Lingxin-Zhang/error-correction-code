from __future__ import annotations

from pathlib import Path

from ofec_research.cnn_v1 import run_training
from ofec_research.config import load_app_config


def main() -> int:
    app = load_app_config(Path("configs/default.yaml"))
    out = run_training(cnn_data_cfg=app.cnn_data, train_cfg=app.cnn_train)
    summary = out["summary"]
    print(f"best_checkpoint: {out['best_checkpoint']}")
    print(f"metrics_path: {out['metrics_path']}")
    print(f"best_epoch: {summary['best_epoch']}")
    print(f"best_val_f1: {summary['best_val_f1']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
