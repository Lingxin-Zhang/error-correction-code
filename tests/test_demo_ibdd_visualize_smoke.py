from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_demo_ibdd_visualize_smoke_runs():
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        "scripts/demo_ibdd_visualize.py",
        "--output-dir",
        "artifacts/ibdd_viz_smoke",
        "--seed",
        "42",
        "--flip-count",
        "6",
    ]
    out = subprocess.run(
        cmd,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
    )
    assert out.returncode == 0
    assert "summary_json:" in out.stdout
    assert "decoded_success:" in out.stdout
    assert "unresolved_png:" in out.stdout
