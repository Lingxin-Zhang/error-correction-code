from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from ofec_research.alignment import run_alignment_gates, write_alignment_report
from ofec_research.cnn_v1.model import build_cnn_v1
from ofec_research.cnn_v1.train import infer_input_channels
from ofec_research.component_code import (
    ComponentCodeConfig,
    build_component_code,
    get_component_code_build_meta,
)
from ofec_research.config import load_app_config
from ofec_research.eval import (
    CompareEvalConfig,
    ComparePolicyConfig,
    EvalConfig,
    export_compare_policy_results,
    export_compare_results,
    export_no_spr_results,
    run_compare_policy_sweep,
    run_compare_sweep,
    run_no_spr_sweep,
)
from ofec_research.manifest import ManifestConfig, create_run_manifest, write_run_manifest
from ofec_research.ofec import OFECConfig
from ofec_research.report import ReportConfig, run_report_aggregation


def _ensure_checkpoint(path: Path, *, feature_mode: str, base_channels: int = 8) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    model = build_cnn_v1(
        in_channels=infer_input_channels(feature_mode),
        base_channels=base_channels,
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 0,
            "best_val_f1": 0.0,
            "bootstrap_checkpoint": True,
        },
        path,
    )
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="One-click reproducible OIF mainline pipeline")
    parser.add_argument(
        "--config",
        default="configs/freeze_oif_mainline.yaml",
        help="Config path (default: configs/freeze_oif_mainline.yaml)",
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/freeze_oif_mainline",
        help="Output root directory",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a tiny smoke version for fast verification",
    )
    parser.add_argument(
        "--no-bootstrap-cnn-checkpoint",
        action="store_true",
        help="Disable auto-bootstrap dummy CNN checkpoint when missing",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    app = load_app_config(config_path)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    ofec_cfg = OFECConfig(
        component_n=app.ofec.component_n,
        component_k=app.ofec.component_k,
        component_t=app.ofec.component_t,
        B=app.ofec.B,
        N=app.ofec.N,
        standard_profile=app.ofec.standard_profile,
        seed=app.simulation.seed,
        dtype=app.ofec.dtype,
        device=app.ofec.device,
    )
    component_code = build_component_code(
        ComponentCodeConfig(
            backend=app.component_code.backend,
            strict_backend=app.component_code.strict_backend,
            device=app.component_code.device,
            dtype=app.component_code.dtype,
        )
    )
    build_meta = get_component_code_build_meta(component_code)

    if app.alignment.enabled:
        alignment_report = run_alignment_gates(
            component_code=component_code,
            ofec_config=ofec_cfg,
            decoder_type=app.ibdd.decoder_type,
            iter_num=app.ibdd.iter_num,
            seed=app.simulation.seed,
            device=app.simulation.device,
            dtype=app.ofec.dtype,
        )
        alignment_path = write_alignment_report(
            alignment_report,
            output_path=out_root / "alignment_report.json",
        )
    else:
        alignment_path = None

    snr_no_spr = (
        list(app.eval_no_spr.snr_db_list[:2]) if args.quick else list(app.eval_no_spr.snr_db_list)
    )
    no_spr_cfg = EvalConfig(
        task=app.eval_no_spr.task,
        decoder_type=app.eval_no_spr.decoder_type,
        iter_num=app.eval_no_spr.iter_num,
        snr_db_list=snr_no_spr,
        frames_per_snr=1 if args.quick else app.eval_no_spr.frames_per_snr,
        min_frames_per_snr=1 if args.quick else app.eval_no_spr.min_frames_per_snr,
        max_frames_per_snr=1 if args.quick else app.eval_no_spr.max_frames_per_snr,
        stop_by_error_count=None if args.quick else app.eval_no_spr.stop_by_error_count,
        seed=app.eval_no_spr.seed,
        device=app.eval_no_spr.device,
        dtype=app.eval_no_spr.dtype,
        bits_per_symbol=app.eval_no_spr.bits_per_symbol,
        code_rate=app.eval_no_spr.code_rate,
        artifacts_dir=str(out_root / "eval_no_spr"),
    )
    no_spr_out = run_no_spr_sweep(
        eval_config=no_spr_cfg,
        ofec_config=ofec_cfg,
        component_code=component_code,
    )
    no_spr_paths = export_no_spr_results(no_spr_out)

    snr_compare = (
        list(app.eval_compare.snr_db_list[:2]) if args.quick else list(app.eval_compare.snr_db_list)
    )
    compare_off_cfg = CompareEvalConfig(
        task=app.eval_compare.task,
        decoder_type=app.eval_compare.decoder_type,
        iter_num=app.eval_compare.iter_num,
        snr_db_list=snr_compare,
        frames_per_snr=1 if args.quick else app.eval_compare.frames_per_snr,
        seed=app.eval_compare.seed,
        enable_cnn_postprocess=False,
        cnn_checkpoint_path=app.eval_compare.cnn_checkpoint_path,
        cnn_threshold=app.eval_compare.cnn_threshold,
        cnn_feature_mode=app.eval_compare.cnn_feature_mode,
        device=app.eval_compare.device,
        dtype=app.eval_compare.dtype,
        bits_per_symbol=app.eval_compare.bits_per_symbol,
        code_rate=app.eval_compare.code_rate,
        artifacts_dir=str(out_root / "eval_compare_off"),
    )
    compare_off_out = run_compare_sweep(
        eval_config=compare_off_cfg,
        ofec_config=ofec_cfg,
        component_code=component_code,
    )
    compare_off_paths = export_compare_results(compare_off_out)

    checkpoint_path = Path(app.eval_compare.cnn_checkpoint_path)
    if checkpoint_path.exists():
        cnn_ckpt = checkpoint_path
    elif args.no_bootstrap_cnn_checkpoint:
        raise FileNotFoundError(
            f"cnn checkpoint not found and bootstrap disabled: {checkpoint_path}"
        )
    else:
        # TODO(research-simplification): this bootstrap checkpoint is random-init
        # and only for reproducibility/smoke; it is not a trained model.
        cnn_ckpt = _ensure_checkpoint(
            out_root / "bootstrap_cnn" / "best.pt",
            feature_mode=app.eval_compare.cnn_feature_mode,
            base_channels=8,
        )

    compare_on_cfg = CompareEvalConfig(
        task=app.eval_compare.task,
        decoder_type=app.eval_compare.decoder_type,
        iter_num=app.eval_compare.iter_num,
        snr_db_list=snr_compare,
        frames_per_snr=1 if args.quick else app.eval_compare.frames_per_snr,
        seed=app.eval_compare.seed,
        enable_cnn_postprocess=True,
        cnn_checkpoint_path=str(cnn_ckpt),
        cnn_threshold=app.eval_compare.cnn_threshold,
        cnn_feature_mode=app.eval_compare.cnn_feature_mode,
        device=app.eval_compare.device,
        dtype=app.eval_compare.dtype,
        bits_per_symbol=app.eval_compare.bits_per_symbol,
        code_rate=app.eval_compare.code_rate,
        artifacts_dir=str(out_root / "eval_compare_on"),
    )
    compare_on_out = run_compare_sweep(
        eval_config=compare_on_cfg,
        ofec_config=ofec_cfg,
        component_code=component_code,
    )
    compare_on_paths = export_compare_results(compare_on_out)

    policy_snr = (
        list(app.eval_compare_policy.snr_db_list[:2])
        if args.quick
        else list(app.eval_compare_policy.snr_db_list)
    )
    policy_thresholds = (
        [app.eval_compare_policy.cnn_threshold_list[0]]
        if args.quick
        else list(app.eval_compare_policy.cnn_threshold_list)
    )
    policy_cfg = ComparePolicyConfig(
        task=app.eval_compare_policy.task,
        decoder_type=app.eval_compare_policy.decoder_type,
        iter_num=app.eval_compare_policy.iter_num,
        snr_db_list=policy_snr,
        min_frames_per_snr=1 if args.quick else app.eval_compare_policy.min_frames_per_snr,
        max_frames_per_snr=1 if args.quick else app.eval_compare_policy.max_frames_per_snr,
        stop_by_error_count=None if args.quick else app.eval_compare_policy.stop_by_error_count,
        seed=app.eval_compare_policy.seed,
        cnn_checkpoint_path=str(cnn_ckpt),
        cnn_feature_mode=app.eval_compare_policy.cnn_feature_mode,
        postprocess_policy=app.eval_compare_policy.postprocess_policy,
        cnn_threshold_list=policy_thresholds,
        device=app.eval_compare_policy.device,
        dtype=app.eval_compare_policy.dtype,
        bits_per_symbol=app.eval_compare_policy.bits_per_symbol,
        code_rate=app.eval_compare_policy.code_rate,
        artifacts_dir=str(out_root / "eval_compare_policy"),
    )
    policy_out = run_compare_policy_sweep(
        policy_config=policy_cfg,
        ofec_config=ofec_cfg,
        component_code=component_code,
    )
    policy_paths = export_compare_policy_results(policy_out)

    report_cfg = ReportConfig(
        task=app.report.task,
        no_spr_csv=str(no_spr_paths["curve_points_csv"]),
        compare_csv=str(compare_on_paths["compare_points_csv"]),
        compare_policy_csv=str(policy_paths["policy_points_csv"]),
        output_dir=str(out_root / "report"),
        ber_metric_mode=app.report.ber_metric_mode,
        target_snr_for_gain_plot=app.report.target_snr_for_gain_plot,
    )
    report_out = run_report_aggregation(report_cfg)

    summary = {
        "task": "freeze_oif_mainline_bundle",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.resolve()),
        "quick": bool(args.quick),
        "backend_requested": build_meta.get("requested_backend"),
        "backend_active": build_meta.get("active_backend"),
        "alignment_report": None if alignment_path is None else str(alignment_path),
        "artifacts": {
            "no_spr": {k: str(v) for k, v in no_spr_paths.items()},
            "compare_off": {k: str(v) for k, v in compare_off_paths.items()},
            "compare_on": {k: str(v) for k, v in compare_on_paths.items()},
            "compare_policy": {k: str(v) for k, v in policy_paths.items()},
            "report": {k: str(v) for k, v in report_out.items()},
        },
    }
    summary_path = out_root / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if app.manifest.enabled:
        manifest_cfg = ManifestConfig(
            enabled=app.manifest.enabled,
            output_dir=str(out_root / "manifests"),
            project_name=app.manifest.project_name,
            include_git_commit=app.manifest.include_git_commit,
            include_config_snapshot=app.manifest.include_config_snapshot,
        )
        manifest = create_run_manifest(
            task="freeze_oif_mainline_bundle",
            config_path=config_path,
            config_snapshot={
                "eval_no_spr": dict(no_spr_cfg.__dict__),
                "eval_compare_off": dict(compare_off_cfg.__dict__),
                "eval_compare_on": dict(compare_on_cfg.__dict__),
                "eval_compare_policy": dict(policy_cfg.__dict__),
                "report": dict(report_cfg.__dict__),
            },
            runtime_meta={
                "seed": app.simulation.seed,
                "decoder_type": app.ibdd.decoder_type,
                "iter_num": app.ibdd.iter_num,
                "device": app.simulation.device,
                "dtype": app.ofec.dtype,
                "backend_requested": build_meta.get("requested_backend"),
                "backend_active": build_meta.get("active_backend"),
                "quick": bool(args.quick),
            },
            artifact_inputs=[
                no_spr_paths["curve_points_csv"],
                compare_off_paths["compare_points_csv"],
                compare_on_paths["compare_points_csv"],
                policy_paths["policy_points_csv"],
                cnn_ckpt,
            ],
            artifact_outputs=[
                summary_path,
                report_out["summary_table_csv"],
                report_out["report_summary_json"],
                report_out["ber_vs_snr_png"],
                report_out["ber_vs_esn0_png"],
                report_out["gain_vs_threshold_png"],
            ],
            checkpoint_path=cnn_ckpt,
            manifest_config=manifest_cfg,
        )
        manifest_path = write_run_manifest(manifest, output_dir=manifest_cfg.output_dir)
    else:
        manifest_path = None

    print(f"no_spr_curve_csv: {no_spr_paths['curve_points_csv']}")
    print(f"compare_off_csv: {compare_off_paths['compare_points_csv']}")
    print(f"compare_on_csv: {compare_on_paths['compare_points_csv']}")
    print(f"compare_policy_csv: {policy_paths['policy_points_csv']}")
    print(f"report_summary_csv: {report_out['summary_table_csv']}")
    print(f"ber_vs_snr_png: {report_out['ber_vs_snr_png']}")
    print(f"ber_vs_esn0_png: {report_out['ber_vs_esn0_png']}")
    print(f"pipeline_summary_json: {summary_path}")
    if manifest_path is not None:
        print(f"pipeline_manifest_json: {manifest_path}")
    if alignment_path is not None:
        print(f"alignment_report_json: {alignment_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
