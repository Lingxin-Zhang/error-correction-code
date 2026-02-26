from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_demo_compare_eval_smoke_runs():
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "scripts/demo_compare_eval.py"]
    out = subprocess.run(
        cmd,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
    )
    assert out.returncode == 0
    assert "compare_points_csv:" in out.stdout
    assert "compare_summary_json:" in out.stdout
