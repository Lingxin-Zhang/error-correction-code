from __future__ import annotations

from pathlib import Path

from ofec_research.component_code import (
    ComponentCodeConfig,
    build_component_code,
    get_component_code_build_meta,
)
from ofec_research.config import load_app_config
from ofec_research.eval import CompareEvalConfig, export_compare_results, run_compare_sweep
from ofec_research.manifest import ManifestConfig, create_run_manifest, write_run_manifest
from ofec_research.ofec import OFECConfig


def main() -> int:
    config_path = Path("configs/default.yaml")
    app = load_app_config(config_path)
    eval_cfg = CompareEvalConfig(
        task=app.eval_compare.task,
        decoder_type=app.eval_compare.decoder_type,
        iter_num=app.eval_compare.iter_num,
        snr_db_list=app.eval_compare.snr_db_list,
        frames_per_snr=app.eval_compare.frames_per_snr,
        seed=app.eval_compare.seed,
        enable_cnn_postprocess=app.eval_compare.enable_cnn_postprocess,
        cnn_checkpoint_path=app.eval_compare.cnn_checkpoint_path,
        cnn_threshold=app.eval_compare.cnn_threshold,
        cnn_feature_mode=app.eval_compare.cnn_feature_mode,
        device=app.eval_compare.device,
        dtype=app.eval_compare.dtype,
        bits_per_symbol=app.eval_compare.bits_per_symbol,
        code_rate=app.eval_compare.code_rate,
        artifacts_dir=app.eval_compare.artifacts_dir,
    )
    ofec_cfg = OFECConfig(
        component_n=app.ofec.component_n,
        component_k=app.ofec.component_k,
        component_t=app.ofec.component_t,
        B=app.ofec.B,
        N=app.ofec.N,
        standard_profile=app.ofec.standard_profile,
        seed=app.ofec.B + app.ofec.N,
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
    out = run_compare_sweep(
        eval_config=eval_cfg,
        ofec_config=ofec_cfg,
        component_code=component_code,
    )
    paths = export_compare_results(out)
    print(f"points: {len(out.points)}")
    print(f"compare_points_csv: {paths['compare_points_csv']}")
    print(f"compare_summary_json: {paths['compare_summary_json']}")
    first = out.points[0]
    print(
        "first_point: "
        f"snr_db={first.snr_db:.2f}, "
        f"cnn_enabled={first.cnn_enabled}, "
        f"post_ibdd={first.post_fec_ber_ibdd:.6e}, "
        f"post_ibdd_cnn={first.post_fec_ber_ibdd_cnn:.6e}, "
        f"gain_abs={first.gain_abs:.6e}"
    )
    print(
        "component_backend: "
        f"requested={build_meta.get('requested_backend', 'n/a')}, "
        f"active={build_meta.get('active_backend', 'n/a')}, "
        f"fallback_used={build_meta.get('fallback_used', False)}"
    )
    if app.manifest.enabled:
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
                "eval_compare": dict(app.eval_compare.__dict__),
            },
            runtime_meta={
                "seed": eval_cfg.seed,
                "decoder_type": eval_cfg.decoder_type,
                "iter_num": eval_cfg.iter_num,
                "device": eval_cfg.device,
                "dtype": eval_cfg.dtype,
                "cnn_enabled": eval_cfg.enable_cnn_postprocess,
                "component_backend_requested": build_meta.get("requested_backend"),
                "component_backend_active": build_meta.get("active_backend"),
            },
            artifact_inputs=(
                [eval_cfg.cnn_checkpoint_path]
                if eval_cfg.enable_cnn_postprocess
                else []
            ),
            artifact_outputs=[paths["compare_points_csv"], paths["compare_summary_json"]],
            checkpoint_path=(
                eval_cfg.cnn_checkpoint_path
                if eval_cfg.enable_cnn_postprocess
                else None
            ),
            manifest_config=manifest_cfg,
        )
        manifest_path = write_run_manifest(manifest, output_dir=manifest_cfg.output_dir)
        print(f"manifest_json: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
