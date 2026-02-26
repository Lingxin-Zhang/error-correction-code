from __future__ import annotations

from pathlib import Path

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.config import load_app_config
from ofec_research.eval import (
    ComparePolicyConfig,
    export_compare_policy_results,
    run_compare_policy_sweep,
)
from ofec_research.manifest import ManifestConfig, create_run_manifest, write_run_manifest
from ofec_research.ofec import OFECConfig


def main() -> int:
    config_path = Path("configs/default.yaml")
    app = load_app_config(config_path)
    cfg = ComparePolicyConfig(
        task=app.eval_compare_policy.task,
        decoder_type=app.eval_compare_policy.decoder_type,
        iter_num=app.eval_compare_policy.iter_num,
        snr_db_list=app.eval_compare_policy.snr_db_list,
        min_frames_per_snr=app.eval_compare_policy.min_frames_per_snr,
        max_frames_per_snr=app.eval_compare_policy.max_frames_per_snr,
        stop_by_error_count=app.eval_compare_policy.stop_by_error_count,
        seed=app.eval_compare_policy.seed,
        cnn_checkpoint_path=app.eval_compare_policy.cnn_checkpoint_path,
        cnn_feature_mode=app.eval_compare_policy.cnn_feature_mode,
        postprocess_policy=app.eval_compare_policy.postprocess_policy,
        cnn_threshold_list=app.eval_compare_policy.cnn_threshold_list,
        device=app.eval_compare_policy.device,
        dtype=app.eval_compare_policy.dtype,
        bits_per_symbol=app.eval_compare_policy.bits_per_symbol,
        code_rate=app.eval_compare_policy.code_rate,
        artifacts_dir=app.eval_compare_policy.artifacts_dir,
    )
    ofec_cfg = OFECConfig(
        component_n=app.ofec.component_n,
        component_k=app.ofec.component_k,
        component_t=app.ofec.component_t,
        B=app.ofec.B,
        N=app.ofec.N,
        seed=app.ofec.B + app.ofec.N,
        dtype=app.ofec.dtype,
        device=app.ofec.device,
    )
    out = run_compare_policy_sweep(
        policy_config=cfg,
        ofec_config=ofec_cfg,
        component_code=PlaceholderEBCH256239Adapter(),
    )
    paths = export_compare_policy_results(out)
    print(f"points: {len(out.points)}")
    print(f"policy_points_csv: {paths['policy_points_csv']}")
    print(f"policy_summary_json: {paths['policy_summary_json']}")
    first = out.points[0]
    print(
        "first_point: "
        f"snr_db={first.snr_db:.2f}, "
        f"threshold={first.threshold:.2f}, "
        f"policy={first.policy}, "
        f"post_ibdd={first.post_fec_ber_ibdd:.6e}, "
        f"post_ibdd_cnn={first.post_fec_ber_ibdd_cnn:.6e}, "
        f"stop_reason={first.stop_reason}"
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
            task=cfg.task,
            config_path=config_path,
            config_snapshot={
                "eval_compare_policy": dict(app.eval_compare_policy.__dict__),
            },
            runtime_meta={
                "seed": cfg.seed,
                "decoder_type": cfg.decoder_type,
                "iter_num": cfg.iter_num,
                "device": cfg.device,
                "dtype": cfg.dtype,
            },
            artifact_inputs=[cfg.cnn_checkpoint_path],
            artifact_outputs=[paths["policy_points_csv"], paths["policy_summary_json"]],
            checkpoint_path=cfg.cnn_checkpoint_path,
            manifest_config=manifest_cfg,
        )
        manifest_path = write_run_manifest(manifest, output_dir=manifest_cfg.output_dir)
        print(f"manifest_json: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
