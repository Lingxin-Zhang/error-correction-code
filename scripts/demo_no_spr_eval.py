from __future__ import annotations

from pathlib import Path

from ofec_research.alignment import run_alignment_gates, write_alignment_report
from ofec_research.component_code import (
    ComponentCodeConfig,
    build_component_code,
    get_component_code_build_meta,
)
from ofec_research.config import load_app_config
from ofec_research.eval import EvalConfig, export_no_spr_results, run_no_spr_sweep
from ofec_research.manifest import ManifestConfig, create_run_manifest, write_run_manifest
from ofec_research.ofec import OFECConfig


def main() -> int:
    config_path = Path("configs/default.yaml")
    # 统一从配置读取所有参数，避免脚本内硬编码。
    app = load_app_config(config_path)
    eval_cfg = EvalConfig(
        task=app.eval_no_spr.task,
        decoder_type=app.eval_no_spr.decoder_type,
        iter_num=app.eval_no_spr.iter_num,
        snr_db_list=app.eval_no_spr.snr_db_list,
        frames_per_snr=app.eval_no_spr.frames_per_snr,
        min_frames_per_snr=app.eval_no_spr.min_frames_per_snr,
        max_frames_per_snr=app.eval_no_spr.max_frames_per_snr,
        stop_by_error_count=app.eval_no_spr.stop_by_error_count,
        seed=app.eval_no_spr.seed,
        device=app.eval_no_spr.device,
        dtype=app.eval_no_spr.dtype,
        bits_per_symbol=app.eval_no_spr.bits_per_symbol,
        code_rate=app.eval_no_spr.code_rate,
        artifacts_dir=app.eval_no_spr.artifacts_dir,
    )
    ofec_cfg = OFECConfig(
        component_n=app.ofec.component_n,
        component_k=app.ofec.component_k,
        component_t=app.ofec.component_t,
        B=app.ofec.B,
        N=app.ofec.N,
        standard_profile=app.ofec.standard_profile,
        seed=app.ibdd.seed,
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
    # 主链路：OFEC encode -> 16QAM -> AWGN -> hard demod -> HD-only iBDD
    out = run_no_spr_sweep(
        eval_config=eval_cfg,
        ofec_config=ofec_cfg,
        component_code=component_code,
    )
    paths = export_no_spr_results(out)
    print(f"points: {len(out.points)}")
    print(f"curve_points_csv: {paths['curve_points_csv']}")
    print(f"run_summary_json: {paths['run_summary_json']}")
    first = out.points[0]
    print(
        "first_point: "
        f"snr_db={first.snr_db:.2f}, "
        f"pre_fec_ber={first.pre_fec_ber:.6e}, "
        f"post_fec_ber={first.post_fec_ber:.6e}, "
        f"frame_count={first.frame_count}, "
        f"stop_reason={first.stop_reason}"
    )
    print(
        "component_backend: "
        f"requested={build_meta.get('requested_backend', 'n/a')}, "
        f"active={build_meta.get('active_backend', 'n/a')}, "
        f"fallback_used={build_meta.get('fallback_used', False)}"
    )
    alignment_path = None
    if app.alignment.enabled:
        # 可选：执行标准对齐 gate，输出 alignment report。
        alignment_report = run_alignment_gates(
            component_code=component_code,
            ofec_config=ofec_cfg,
            decoder_type=eval_cfg.decoder_type,
            iter_num=eval_cfg.iter_num,
            seed=eval_cfg.seed,
            device=eval_cfg.device,
            dtype=eval_cfg.dtype,
        )
        alignment_path = write_alignment_report(
            alignment_report,
            output_path=app.alignment.output_path,
        )
        print(f"alignment_report_json: {alignment_path}")
        if app.alignment.fail_on_error and (not alignment_report.all_passed):
            raise RuntimeError(
                "alignment gates failed and alignment.fail_on_error=true; "
                f"report path: {alignment_path}"
            )
    if app.manifest.enabled:
        # 可选：为本次运行写 manifest，便于后续结果追溯。
        manifest_cfg = ManifestConfig(
            enabled=app.manifest.enabled,
            output_dir=app.manifest.output_dir,
            project_name=app.manifest.project_name,
            include_git_commit=app.manifest.include_git_commit,
            include_config_snapshot=app.manifest.include_config_snapshot,
        )
        manifest = create_run_manifest(
            task=eval_cfg.task,
            config_path=config_path,
            config_snapshot={
                "eval_no_spr": dict(app.eval_no_spr.__dict__),
            },
            runtime_meta={
                "seed": eval_cfg.seed,
                "decoder_type": eval_cfg.decoder_type,
                "iter_num": eval_cfg.iter_num,
                "device": eval_cfg.device,
                "dtype": eval_cfg.dtype,
                "component_backend_requested": build_meta.get("requested_backend"),
                "component_backend_active": build_meta.get("active_backend"),
            },
            artifact_inputs=[],
            artifact_outputs=(
                [paths["curve_points_csv"], paths["run_summary_json"]]
                if alignment_path is None
                else [paths["curve_points_csv"], paths["run_summary_json"], alignment_path]
            ),
            checkpoint_path=None,
            manifest_config=manifest_cfg,
        )
        manifest_path = write_run_manifest(manifest, output_dir=manifest_cfg.output_dir)
        print(f"manifest_json: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
