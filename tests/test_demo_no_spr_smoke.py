from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_demo_no_spr_eval_smoke_runs_with_alignment_gate_output():
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "scripts/demo_no_spr_eval.py"]
    out = subprocess.run(
        cmd,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
    )
    assert out.returncode == 0
    assert "curve_points_csv:" in out.stdout
    assert "run_summary_json:" in out.stdout
    assert "alignment_report_json:" in out.stdout
