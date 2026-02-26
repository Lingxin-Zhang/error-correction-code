from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from ofec_research.cnn_v1.model import build_cnn_v1
from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.eval.compare_policy import (
    ComparePolicyConfig,
    export_compare_policy_results,
    run_compare_policy_sweep,
)
from ofec_research.ofec import OFECConfig


def _write_constant_ckpt(path: Path, in_channels: int = 3, base_channels: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model = build_cnn_v1(in_channels=in_channels, base_channels=base_channels)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "best_val_f1": 0.0,
        },
        path,
    )
    return path


def _build_cfg(tmp_path: Path, ckpt: Path, *, policy: str = "flip_confident") -> ComparePolicyConfig:
    return ComparePolicyConfig(
        task="eval_compare_policy",
        decoder_type="ibdd_hd_only",
        iter_num=3,
        snr_db_list=[7.0, 8.0],
        min_frames_per_snr=2,
        max_frames_per_snr=3,
        stop_by_error_count=None,
        seed=42,
        cnn_checkpoint_path=str(ckpt),
        cnn_feature_mode="before_after_xor",
        postprocess_policy=policy,
        cnn_threshold_list=[0.5, 0.9],
        device="cpu",
        dtype="uint8",
        bits_per_symbol=4,
        code_rate=0.8,
        artifacts_dir=str(tmp_path / "policy"),
    )


def test_threshold_scan_point_count(tmp_path: Path):
    ckpt = _write_constant_ckpt(tmp_path / "best.pt")
    out = run_compare_policy_sweep(
        policy_config=_build_cfg(tmp_path, ckpt),
        ofec_config=OFECConfig(B=16, N=128, seed=9),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    assert len(out.points) == 2 * 2


def test_policy_switch_flip_all_vs_flip_confident(tmp_path: Path):
    ckpt = _write_constant_ckpt(tmp_path / "best.pt")
    base = _build_cfg(tmp_path, ckpt)
    cfg_all = ComparePolicyConfig(**{**base.__dict__, "postprocess_policy": "flip_all", "cnn_threshold_list": [0.9]})
    cfg_conf = ComparePolicyConfig(**{**base.__dict__, "postprocess_policy": "flip_confident", "cnn_threshold_list": [0.9]})
    ofec_cfg = OFECConfig(B=16, N=128, seed=10)
    comp = PlaceholderEBCH256239Adapter()
    out_all = run_compare_policy_sweep(policy_config=cfg_all, ofec_config=ofec_cfg, component_code=comp)
    out_conf = run_compare_policy_sweep(policy_config=cfg_conf, ofec_config=ofec_cfg, component_code=comp)
    assert out_all.points[0].post_errors_ibdd_cnn != out_conf.points[0].post_errors_ibdd_cnn


def test_stop_by_error_count_respects_min_and_max(tmp_path: Path):
    ckpt = _write_constant_ckpt(tmp_path / "best.pt")
    base = _build_cfg(tmp_path, ckpt, policy="flip_all")
    cfg = ComparePolicyConfig(
        **{
            **base.__dict__,
            "snr_db_list": [8.0],
            "cnn_threshold_list": [0.5],
            "min_frames_per_snr": 1,
            "max_frames_per_snr": 5,
            "stop_by_error_count": 1,
        }
    )
    out = run_compare_policy_sweep(
        policy_config=cfg,
        ofec_config=OFECConfig(B=16, N=128, seed=11),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    p = out.points[0]
    assert 1 <= p.frame_count <= 5
    assert p.stop_reason == "stop_by_error_count"


def test_seed_reproducibility(tmp_path: Path):
    ckpt = _write_constant_ckpt(tmp_path / "best.pt")
    cfg = _build_cfg(tmp_path, ckpt)
    ofec_cfg = OFECConfig(B=16, N=128, seed=17)
    comp = PlaceholderEBCH256239Adapter()
    out1 = run_compare_policy_sweep(policy_config=cfg, ofec_config=ofec_cfg, component_code=comp)
    out2 = run_compare_policy_sweep(policy_config=cfg, ofec_config=ofec_cfg, component_code=comp)
    assert [p.post_errors_ibdd for p in out1.points] == [p.post_errors_ibdd for p in out2.points]
    assert [p.post_errors_ibdd_cnn for p in out1.points] == [p.post_errors_ibdd_cnn for p in out2.points]
    assert [p.frame_count for p in out1.points] == [p.frame_count for p in out2.points]


def test_export_fields_complete(tmp_path: Path):
    ckpt = _write_constant_ckpt(tmp_path / "best.pt")
    out = run_compare_policy_sweep(
        policy_config=_build_cfg(tmp_path, ckpt),
        ofec_config=OFECConfig(B=16, N=128, seed=20),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    paths = export_compare_policy_results(out, artifacts_dir=tmp_path / "export")
    with paths["policy_points_csv"].open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    required = {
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
    }
    assert required.issubset(rows[0].keys())
    payload = json.loads(paths["policy_summary_json"].read_text(encoding="utf-8"))
    assert payload["task"] == "eval_compare_policy"


def test_checkpoint_error_paths(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        run_compare_policy_sweep(
            policy_config=_build_cfg(tmp_path, tmp_path / "missing.pt"),
            ofec_config=OFECConfig(B=16, N=128, seed=1),
            component_code=PlaceholderEBCH256239Adapter(),
        )

    bad = tmp_path / "bad.pt"
    torch.save({"model_state_dict": {"x": torch.zeros(1)}}, bad)
    with pytest.raises(KeyError, match="net\\.0\\.weight"):
        run_compare_policy_sweep(
            policy_config=_build_cfg(tmp_path, bad),
            ofec_config=OFECConfig(B=16, N=128, seed=1),
            component_code=PlaceholderEBCH256239Adapter(),
        )
