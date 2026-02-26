from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_demo_freeze_pipeline_quick_smoke():
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        "scripts/demo_freeze_pipeline.py",
        "--config",
        "configs/freeze_oif_mainline.yaml",
        "--quick",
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
    assert "no_spr_curve_csv:" in out.stdout
    assert "compare_off_csv:" in out.stdout
    assert "compare_on_csv:" in out.stdout
    assert "ber_vs_esn0_png:" in out.stdout
    assert "pipeline_manifest_json:" in out.stdout
