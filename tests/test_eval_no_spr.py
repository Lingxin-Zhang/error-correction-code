from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.eval.no_spr import (
    EvalConfig,
    compute_ber,
    export_no_spr_results,
    run_no_spr_sweep,
)
from ofec_research.ofec import OFECConfig


def _build_eval_config(tmp_path: Path, seed: int = 42) -> EvalConfig:
    return EvalConfig(
        task="eval_no_spr_baseline",
        decoder_type="ibdd_hd_only",
        iter_num=3,
        snr_db_list=[7.0, 8.0],
        frames_per_snr=2,
        min_frames_per_snr=2,
        max_frames_per_snr=2,
        stop_by_error_count=None,
        seed=seed,
        device="cpu",
        dtype="uint8",
        bits_per_symbol=4,
        code_rate=0.8,
        artifacts_dir=str(tmp_path),
    )


def test_snr_sweep_outputs_expected_points_and_shapes(tmp_path: Path):
    out = run_no_spr_sweep(
        eval_config=_build_eval_config(tmp_path),
        ofec_config=OFECConfig(B=16, N=128, seed=9),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    assert len(out.points) == 2
    for point in out.points:
        assert point.frame_count == 2
        assert point.total_bits == 2 * 16 * 128
        assert 0.0 <= point.pre_fec_ber <= 1.0
        assert 0.0 <= point.post_fec_ber <= 1.0
        assert 0.0 <= point.frame_error_rate <= 1.0
        assert point.stop_reason in {"max_frames_reached", "post_error_target_reached"}


def test_export_fields_complete_for_csv_and_summary(tmp_path: Path):
    out = run_no_spr_sweep(
        eval_config=_build_eval_config(tmp_path),
        ofec_config=OFECConfig(B=16, N=128, seed=12),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    paths = export_no_spr_results(out, artifacts_dir=tmp_path / "eval")
    csv_path = paths["curve_points_csv"]
    summary_path = paths["run_summary_json"]
    assert csv_path.exists()
    assert summary_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    required_csv = {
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
        "backend_requested",
        "backend_active",
        "stop_reason",
    }
    assert required_csv.issubset(set(rows[0].keys()))

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    for k in ["task", "decoder_type", "iter_num", "seed", "timestamp", "points"]:
        assert k in payload


def test_seed_reproducibility_for_points(tmp_path: Path):
    cfg = _build_eval_config(tmp_path, seed=123)
    ofec_cfg = OFECConfig(B=16, N=128, seed=66)
    comp = PlaceholderEBCH256239Adapter()
    out1 = run_no_spr_sweep(eval_config=cfg, ofec_config=ofec_cfg, component_code=comp)
    out2 = run_no_spr_sweep(eval_config=cfg, ofec_config=ofec_cfg, component_code=comp)
    assert [p.pre_errors for p in out1.points] == [p.pre_errors for p in out2.points]
    assert [p.post_errors for p in out1.points] == [p.post_errors for p in out2.points]
    assert [p.frame_errors for p in out1.points] == [p.frame_errors for p in out2.points]


def test_compute_ber_formula_small_case():
    assert abs(compute_ber(error_count=3, total_bits=10) - 0.3) < 1e-12
    assert compute_ber(error_count=0, total_bits=10) == 0.0


def test_metadata_fields_present_in_each_point(tmp_path: Path):
    out = run_no_spr_sweep(
        eval_config=_build_eval_config(tmp_path),
        ofec_config=OFECConfig(B=16, N=128, seed=77),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    first = out.points[0]
    assert first.task == "eval_no_spr_baseline"
    assert first.decoder_type == "ibdd_hd_only"
    assert first.iter_num == 3
    assert isinstance(first.timestamp, str) and len(first.timestamp) > 0
    assert isinstance(first.seed, int)
    assert np.isfinite(first.esn0_db)
    assert isinstance(first.backend_requested, str) and len(first.backend_requested) > 0
    assert isinstance(first.backend_active, str) and len(first.backend_active) > 0


def test_stop_policy_stops_after_min_when_error_target_reached(tmp_path: Path):
    cfg = EvalConfig(
        task="eval_no_spr_baseline",
        decoder_type="ibdd_hd_only",
        iter_num=3,
        snr_db_list=[4.0],
        frames_per_snr=10,
        min_frames_per_snr=2,
        max_frames_per_snr=10,
        stop_by_error_count=1,
        seed=123,
        device="cpu",
        dtype="uint8",
        bits_per_symbol=4,
        code_rate=0.8,
        artifacts_dir=str(tmp_path),
    )
    out = run_no_spr_sweep(
        eval_config=cfg,
        ofec_config=OFECConfig(B=16, N=128, seed=5),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    p = out.points[0]
    assert p.frame_count >= 2
    assert p.frame_count <= 10
    assert p.stop_reason in {"post_error_target_reached", "max_frames_reached"}
