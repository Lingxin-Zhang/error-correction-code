from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ofec_research.cnn_v1.model import build_cnn_v1
from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.eval.compare import (
    CompareEvalConfig,
    export_compare_results,
    run_compare_sweep,
)
from ofec_research.ofec import OFECConfig


def _write_dummy_ckpt(path: Path, in_channels: int = 3, base_channels: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = build_cnn_v1(in_channels=in_channels, base_channels=base_channels)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "best_val_f1": 0.0,
        },
        path,
    )
    return path


def _build_cfg(tmp_path: Path, ckpt: Path, seed: int = 42) -> CompareEvalConfig:
    return CompareEvalConfig(
        task="eval_compare_ibdd_vs_ibdd_cnn",
        decoder_type="ibdd_hd_only",
        iter_num=3,
        snr_db_list=[7.0, 8.0],
        frames_per_snr=2,
        seed=seed,
        enable_cnn_postprocess=True,
        cnn_checkpoint_path=str(ckpt),
        cnn_threshold=0.5,
        cnn_feature_mode="before_after_xor",
        device="cpu",
        dtype="uint8",
        bits_per_symbol=4,
        code_rate=0.8,
        artifacts_dir=str(tmp_path / "compare"),
    )


def test_compare_sweep_points_and_shapes(tmp_path: Path):
    ckpt = _write_dummy_ckpt(tmp_path / "best.pt", in_channels=3)
    out = run_compare_sweep(
        eval_config=_build_cfg(tmp_path, ckpt),
        ofec_config=OFECConfig(B=16, N=128, seed=9),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    assert len(out.points) == 2
    for p in out.points:
        assert p.total_bits == 2 * 16 * 128
        assert p.frame_count == 2
        assert 0.0 <= p.pre_fec_ber <= 1.0
        assert 0.0 <= p.post_fec_ber_ibdd <= 1.0
        assert 0.0 <= p.post_fec_ber_ibdd_cnn <= 1.0


def test_compare_export_fields_complete(tmp_path: Path):
    ckpt = _write_dummy_ckpt(tmp_path / "best.pt", in_channels=3)
    out = run_compare_sweep(
        eval_config=_build_cfg(tmp_path, ckpt),
        ofec_config=OFECConfig(B=16, N=128, seed=10),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    paths = export_compare_results(out, artifacts_dir=tmp_path / "export")
    csv_path = paths["compare_points_csv"]
    summary_path = paths["compare_summary_json"]
    assert csv_path.exists()
    assert summary_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    required = {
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
        "cnn_enabled",
        "backend_requested",
        "backend_active",
    }
    assert required.issubset(set(rows[0].keys()))

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["task"] == "eval_compare_ibdd_vs_ibdd_cnn"
    assert len(payload["points"]) == 2


def test_compare_seed_reproducibility(tmp_path: Path):
    ckpt = _write_dummy_ckpt(tmp_path / "best.pt", in_channels=3)
    cfg = _build_cfg(tmp_path, ckpt, seed=123)
    ofec_cfg = OFECConfig(B=16, N=128, seed=17)
    comp = PlaceholderEBCH256239Adapter()
    out1 = run_compare_sweep(eval_config=cfg, ofec_config=ofec_cfg, component_code=comp)
    out2 = run_compare_sweep(eval_config=cfg, ofec_config=ofec_cfg, component_code=comp)
    assert [p.pre_errors for p in out1.points] == [p.pre_errors for p in out2.points]
    assert [p.post_errors_ibdd for p in out1.points] == [p.post_errors_ibdd for p in out2.points]
    assert [p.post_errors_ibdd_cnn for p in out1.points] == [p.post_errors_ibdd_cnn for p in out2.points]


def test_compare_branch_consistency_constraints(tmp_path: Path):
    ckpt = _write_dummy_ckpt(tmp_path / "best.pt", in_channels=3)
    out = run_compare_sweep(
        eval_config=_build_cfg(tmp_path, ckpt),
        ofec_config=OFECConfig(B=16, N=128, seed=22),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    for p in out.points:
        assert p.total_bits == p.frame_count * 16 * 128
        assert abs(p.gain_abs - (p.post_fec_ber_ibdd - p.post_fec_ber_ibdd_cnn)) < 1e-12
        assert 0 <= p.frame_errors_ibdd <= p.frame_count
        assert 0 <= p.frame_errors_ibdd_cnn <= p.frame_count


def test_missing_or_bad_checkpoint_raises_clear_error(tmp_path: Path):
    missing = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        run_compare_sweep(
            eval_config=_build_cfg(tmp_path, missing),
            ofec_config=OFECConfig(B=16, N=128, seed=1),
            component_code=PlaceholderEBCH256239Adapter(),
        )

    bad = tmp_path / "bad.pt"
    torch.save({"model_state_dict": {"x": torch.zeros(1)}}, bad)
    with pytest.raises(KeyError, match="net\\.0\\.weight"):
        run_compare_sweep(
            eval_config=_build_cfg(tmp_path, bad),
            ofec_config=OFECConfig(B=16, N=128, seed=1),
            component_code=PlaceholderEBCH256239Adapter(),
        )


def test_compare_runs_without_checkpoint_when_cnn_disabled(tmp_path: Path):
    cfg = _build_cfg(tmp_path, tmp_path / "missing.pt")
    cfg = CompareEvalConfig(**{**cfg.__dict__, "enable_cnn_postprocess": False})
    out = run_compare_sweep(
        eval_config=cfg,
        ofec_config=OFECConfig(B=16, N=128, seed=4),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    assert len(out.points) == 2
    for p in out.points:
        assert p.cnn_enabled is False
        assert p.post_errors_ibdd_cnn == p.post_errors_ibdd
        assert abs(p.gain_abs) < 1e-12
