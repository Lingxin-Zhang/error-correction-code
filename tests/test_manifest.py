from __future__ import annotations

import json
from pathlib import Path

import pytest

from ofec_research.manifest import (
    ManifestConfig,
    create_run_manifest,
    link_report_to_runs,
    load_run_manifest,
    write_run_manifest,
)


def _manifest_cfg(tmp_path: Path) -> ManifestConfig:
    return ManifestConfig(
        enabled=True,
        output_dir=str(tmp_path / "manifests"),
        project_name="ofec-research",
        include_git_commit=False,
        include_config_snapshot=True,
    )


def test_manifest_write_load_fields_complete(tmp_path: Path):
    cfg = _manifest_cfg(tmp_path)
    m = create_run_manifest(
        task="eval_no_spr_baseline",
        config_path="configs/default.yaml",
        config_snapshot={"k": "v"},
        runtime_meta={"seed": 42, "decoder_type": "ibdd_hd_only", "iter_num": 5},
        artifact_inputs=["a.csv"],
        artifact_outputs=["b.csv", "c.json"],
        checkpoint_path=None,
        manifest_config=cfg,
    )
    path = write_run_manifest(m, output_dir=cfg.output_dir)
    loaded = load_run_manifest(path)
    assert loaded.task == "eval_no_spr_baseline"
    assert loaded.config_ref is not None
    assert loaded.config_snapshot == {"k": "v"}
    assert loaded.runtime_meta["seed"] == 42
    assert len(loaded.artifact_outputs) == 2


def test_manifest_repeatability_excluding_run_id_timestamp(tmp_path: Path):
    cfg = _manifest_cfg(tmp_path)
    kwargs = dict(
        task="eval_compare",
        config_path="configs/default.yaml",
        config_snapshot={"x": 1},
        runtime_meta={"seed": 1, "decoder_type": "ibdd_hd_only", "iter_num": 5},
        artifact_inputs=["in.csv"],
        artifact_outputs=["out.csv"],
        checkpoint_path="ckpt.pt",
        manifest_config=cfg,
    )
    a = create_run_manifest(**kwargs)
    b = create_run_manifest(**kwargs)
    da = a.__dict__.copy()
    db = b.__dict__.copy()
    da.pop("run_id")
    da.pop("timestamp")
    db.pop("run_id")
    db.pop("timestamp")
    assert da == db


def test_link_report_to_upstream_runs(tmp_path: Path):
    cfg = _manifest_cfg(tmp_path)
    up1 = create_run_manifest(
        task="eval_no_spr_baseline",
        config_path="configs/default.yaml",
        config_snapshot=None,
        runtime_meta={},
        artifact_inputs=[],
        artifact_outputs=["artifacts/eval_no_spr/curve_points.csv"],
        checkpoint_path=None,
        manifest_config=cfg,
        run_id="run_a",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    up2 = create_run_manifest(
        task="eval_compare",
        config_path="configs/default.yaml",
        config_snapshot=None,
        runtime_meta={},
        artifact_inputs=[],
        artifact_outputs=["artifacts/eval_compare/compare_points.csv"],
        checkpoint_path=None,
        manifest_config=cfg,
        run_id="run_b",
        timestamp="2026-01-01T00:00:01+00:00",
    )
    report = create_run_manifest(
        task="report_aggregation",
        config_path="configs/default.yaml",
        config_snapshot=None,
        runtime_meta={},
        artifact_inputs=[
            "artifacts/eval_no_spr/curve_points.csv",
            "artifacts/eval_compare/compare_points.csv",
        ],
        artifact_outputs=["artifacts/report/summary_table.csv"],
        checkpoint_path=None,
        manifest_config=cfg,
        run_id="report_run",
        timestamp="2026-01-01T00:00:10+00:00",
    )
    linked = link_report_to_runs(report, [up1, up2])
    assert linked.dependency_runs == ["run_a", "run_b"]


def test_manifest_missing_fields_and_args_raise_clear_errors(tmp_path: Path):
    cfg = _manifest_cfg(tmp_path)
    with pytest.raises(ValueError, match="either config_path or config_snapshot"):
        create_run_manifest(
            task="x",
            config_path=None,
            config_snapshot=None,
            runtime_meta={},
            artifact_inputs=[],
            artifact_outputs=[],
            checkpoint_path=None,
            manifest_config=cfg,
        )

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"run_id": "1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required field"):
        load_run_manifest(bad)
