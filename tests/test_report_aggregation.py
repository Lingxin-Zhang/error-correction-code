from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ofec_research.report.aggregate import ReportConfig, run_report_aggregation


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return path


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    no_spr = _write_csv(
        tmp_path / "curve_points.csv",
        [
            "task",
            "decoder_type",
            "iter_num",
            "snr_db",
            "esn0_db",
            "seed",
            "timestamp",
            "total_bits",
            "pre_errors",
            "post_errors",
            "pre_fec_ber",
            "post_fec_ber",
            "frame_count",
            "frame_errors",
            "frame_error_rate",
        ],
        [
            {
                "task": "eval_no_spr_baseline",
                "decoder_type": "ibdd_hd_only",
                "iter_num": "5",
                "snr_db": "8.0",
                "esn0_db": "2.95",
                "seed": "42",
                "timestamp": "2026-02-25T00:00:00+00:00",
                "total_bits": "8192",
                "pre_errors": "1000",
                "post_errors": "900",
                "pre_fec_ber": "0.1221",
                "post_fec_ber": "0.1098",
                "frame_count": "4",
                "frame_errors": "4",
                "frame_error_rate": "1.0",
            }
        ],
    )
    compare = _write_csv(
        tmp_path / "compare_points.csv",
        [
            "task",
            "decoder_type",
            "iter_num",
            "snr_db",
            "esn0_db",
            "seed",
            "timestamp",
            "total_bits",
            "pre_errors",
            "post_errors_ibdd",
            "post_errors_ibdd_cnn",
            "pre_fec_ber",
            "post_fec_ber_ibdd",
            "post_fec_ber_ibdd_cnn",
            "gain_abs",
            "frame_count",
            "frame_errors_ibdd",
            "frame_errors_ibdd_cnn",
            "frame_error_rate_ibdd",
            "frame_error_rate_ibdd_cnn",
        ],
        [
            {
                "task": "eval_compare_ibdd_vs_ibdd_cnn",
                "decoder_type": "ibdd_hd_only",
                "iter_num": "5",
                "snr_db": "8.0",
                "esn0_db": "2.95",
                "seed": "42",
                "timestamp": "2026-02-25T00:00:00+00:00",
                "total_bits": "8192",
                "pre_errors": "1000",
                "post_errors_ibdd": "900",
                "post_errors_ibdd_cnn": "850",
                "pre_fec_ber": "0.1221",
                "post_fec_ber_ibdd": "0.1098",
                "post_fec_ber_ibdd_cnn": "0.1038",
                "gain_abs": "0.0060",
                "frame_count": "4",
                "frame_errors_ibdd": "4",
                "frame_errors_ibdd_cnn": "4",
                "frame_error_rate_ibdd": "1.0",
                "frame_error_rate_ibdd_cnn": "1.0",
            }
        ],
    )
    policy = _write_csv(
        tmp_path / "policy_points.csv",
        [
            "task",
            "decoder_type",
            "iter_num",
            "policy",
            "threshold",
            "snr_db",
            "esn0_db",
            "seed",
            "timestamp",
            "total_bits",
            "frame_count",
            "pre_errors",
            "post_errors_ibdd",
            "post_errors_ibdd_cnn",
            "pre_fec_ber",
            "post_fec_ber_ibdd",
            "post_fec_ber_ibdd_cnn",
            "gain_abs",
            "stop_reason",
        ],
        [
            {
                "task": "eval_compare_policy",
                "decoder_type": "ibdd_hd_only",
                "iter_num": "5",
                "policy": "flip_confident",
                "threshold": "0.7",
                "snr_db": "8.0",
                "esn0_db": "2.95",
                "seed": "42",
                "timestamp": "2026-02-25T00:00:00+00:00",
                "total_bits": "8192",
                "frame_count": "4",
                "pre_errors": "1000",
                "post_errors_ibdd": "900",
                "post_errors_ibdd_cnn": "840",
                "pre_fec_ber": "0.1221",
                "post_fec_ber_ibdd": "0.1098",
                "post_fec_ber_ibdd_cnn": "0.1025",
                "gain_abs": "0.0073",
                "stop_reason": "max_frames_reached",
            }
        ],
    )
    return no_spr, compare, policy


def _build_cfg(tmp_path: Path, no_spr: Path, compare: Path, policy: Path) -> ReportConfig:
    return ReportConfig(
        task="report_aggregation",
        no_spr_csv=str(no_spr),
        compare_csv=str(compare),
        compare_policy_csv=str(policy),
        output_dir=str(tmp_path / "report"),
        ber_metric_mode="post_fec_ber",
        target_snr_for_gain_plot=8.0,
    )


def test_report_aggregation_outputs_files_and_columns(tmp_path: Path):
    no_spr, compare, policy = _write_inputs(tmp_path)
    out = run_report_aggregation(_build_cfg(tmp_path, no_spr, compare, policy))
    assert out["summary_table_csv"].exists()
    assert out["report_summary_json"].exists()
    assert out["ber_vs_snr_png"].exists()
    assert out["ber_vs_esn0_png"].exists()
    assert out["gain_vs_threshold_png"].exists()

    with out["summary_table_csv"].open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0
    required = {
        "source",
        "branch",
        "snr_db",
        "esn0_db",
        "threshold",
        "metric_name",
        "metric_value",
        "task",
        "decoder_type",
        "iter_num",
        "seed",
        "timestamp",
        "source_path",
    }
    assert required.issubset(rows[0].keys())


def test_report_missing_required_field_has_clear_error(tmp_path: Path):
    no_spr, compare, policy = _write_inputs(tmp_path)
    bad_compare = tmp_path / "bad_compare.csv"
    with compare.open("r", encoding="utf-8", newline="") as f_in:
        rows = list(csv.DictReader(f_in))
    fieldnames = [x for x in rows[0].keys() if x != "gain_abs"]
    _write_csv(bad_compare, fieldnames, [{k: v for k, v in rows[0].items() if k in fieldnames}])
    cfg = _build_cfg(tmp_path, no_spr, bad_compare, policy)
    with pytest.raises(ValueError, match="missing required field"):
        run_report_aggregation(cfg)


def test_report_repeatability_same_input(tmp_path: Path):
    no_spr, compare, policy = _write_inputs(tmp_path)
    cfg = _build_cfg(tmp_path, no_spr, compare, policy)
    out1 = run_report_aggregation(cfg)
    out2 = run_report_aggregation(cfg)
    csv1 = out1["summary_table_csv"].read_text(encoding="utf-8")
    csv2 = out2["summary_table_csv"].read_text(encoding="utf-8")
    assert csv1 == csv2
    s1 = json.loads(out1["report_summary_json"].read_text(encoding="utf-8"))
    s2 = json.loads(out2["report_summary_json"].read_text(encoding="utf-8"))
    assert s1["rows_loaded_by_source"] == s2["rows_loaded_by_source"]
    assert s1["snr_coverage"] == s2["snr_coverage"]
    assert s1["threshold_coverage"] == s2["threshold_coverage"]
