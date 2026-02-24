import json
import os
from pathlib import Path
import subprocess
import sys

from ofec_research.config import SimulationConfig, load_config, snr_db_to_esn0_db


def test_load_config_reads_required_fields():
    cfg = load_config(Path("configs/default.yaml"))
    assert isinstance(cfg, SimulationConfig)
    assert cfg.decoder_type == "ibdd_hd_only"
    assert cfg.iter_num == 5
    assert cfg.seed == 42


def test_snr_to_esn0_conversion_matches_formula():
    # Es/N0(dB) = SNR(dB) - 10*log10(bits_per_symbol * code_rate)
    out = snr_db_to_esn0_db(snr_db=8.0, bits_per_symbol=4, code_rate=0.8)
    assert round(out, 6) == round(8.0 - 10.0 * __import__("math").log10(3.2), 6)


def test_cli_dry_run_prints_json_summary():
    cmd = [
        sys.executable,
        "-m",
        "ofec_research.cli",
        "--config",
        "configs/default.yaml",
        "--dry-run",
    ]
    out = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
    )
    assert out.returncode == 0
    payload = json.loads(out.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["decoder_type"] == "ibdd_hd_only"
    assert "snr_db" in payload and "esn0_db" in payload
