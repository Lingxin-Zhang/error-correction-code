import json
import os
from pathlib import Path
import subprocess
import sys

from ofec_research.config import (
    AppConfig,
    SimulationConfig,
    load_app_config,
    load_config,
    snr_db_to_esn0_db,
)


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


def test_load_app_config_reads_ofec_section():
    cfg = load_app_config(Path("configs/default.yaml"))
    assert isinstance(cfg, AppConfig)
    assert cfg.ofec.B == 16
    assert cfg.ofec.N == 128
    assert cfg.ofec.standard_profile == "oif_800zr"
    assert cfg.ofec.component_n == 256
    assert cfg.ibdd.iter_num == 5
    assert cfg.ibdd.early_stop_no_correction is True
    assert cfg.mining.enabled is True
    assert cfg.mining.label_policy == "bit_level_v1"
    assert cfg.mining.export_format == "npz"
    assert cfg.cnn_data.data_dir == "artifacts/mining"
    assert cfg.cnn_data.feature_mode == "before_after_xor"
    assert cfg.cnn_data.label_mode == "unresolved"
    assert cfg.cnn_train.epochs == 2
    assert cfg.cnn_train.lr == 0.001
    assert cfg.cnn_train.save_dir == "artifacts/cnn_v1"
    assert cfg.eval_no_spr.task == "eval_no_spr_baseline"
    assert cfg.eval_no_spr.frames_per_snr == 4
    assert cfg.eval_no_spr.min_frames_per_snr == 4
    assert cfg.eval_no_spr.max_frames_per_snr == 4
    assert cfg.eval_no_spr.stop_by_error_count is None
    assert cfg.eval_no_spr.snr_db_list == [6.0, 8.0, 10.0]
    assert cfg.eval_compare.task == "eval_compare_ibdd_vs_ibdd_cnn"
    assert cfg.eval_compare.enable_cnn_postprocess is False
    assert cfg.eval_compare.cnn_feature_mode == "before_after_xor"
    assert cfg.eval_compare.artifacts_dir == "artifacts/eval_compare"
    assert cfg.eval_compare_policy.task == "eval_compare_policy"
    assert cfg.eval_compare_policy.postprocess_policy == "flip_confident"
    assert cfg.eval_compare_policy.cnn_threshold_list == [0.5, 0.7]
    assert cfg.report.task == "report_aggregation"
    assert cfg.report.output_dir == "artifacts/report"
    assert cfg.manifest.enabled is True
    assert cfg.manifest.output_dir == "artifacts/manifests"
    assert cfg.component_code.backend == "real_ebch"
    assert cfg.component_code.strict_backend is False
    assert cfg.alignment.enabled is True
    assert cfg.alignment.fail_on_error is False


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


def test_freeze_config_loads_oif_mainline_values():
    cfg = load_app_config(Path("configs/freeze_oif_mainline.yaml"))
    assert cfg.ofec.standard_profile == "oif_800zr"
    assert cfg.component_code.backend == "real_ebch"
    assert cfg.eval_no_spr.artifacts_dir.startswith("artifacts/freeze_oif_mainline")
