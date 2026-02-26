from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_demo_failed_mining_and_visualize_smoke():
    repo_root = Path(__file__).resolve().parents[1]
    mine_cmd = [
        sys.executable,
        "scripts/demo_mining_failed_batch.py",
        "--output-dir",
        "artifacts/failed_mining_smoke",
        "--snr-db-list",
        "4.0",
        "--target-failed-per-snr",
        "1",
        "--max-frames-per-snr",
        "10",
        "--seed",
        "42",
    ]
    out1 = subprocess.run(
        mine_cmd,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
    )
    assert out1.returncode == 0
    assert "summary_json:" in out1.stdout
    assert "exported_samples:" in out1.stdout

    vis_cmd = [
        sys.executable,
        "scripts/demo_mining_visualize_batch.py",
        "--input-dir",
        "artifacts/failed_mining_smoke",
        "--output-dir",
        "artifacts/failed_mining_smoke_viz",
        "--max-samples",
        "5",
    ]
    out2 = subprocess.run(
        vis_cmd,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
    )
    assert out2.returncode == 0
    assert "summary_json:" in out2.stdout
    assert "index_csv:" in out2.stdout
