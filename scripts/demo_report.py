from __future__ import annotations

from pathlib import Path

from ofec_research.config import load_app_config
from ofec_research.manifest import (
    ManifestConfig,
    create_run_manifest,
    link_report_to_runs,
    load_run_manifest,
    write_run_manifest,
)
from ofec_research.report import ReportConfig, run_report_aggregation


def main() -> int:
    config_path = Path("configs/default.yaml")
    app = load_app_config(config_path)
    cfg = ReportConfig(
        task=app.report.task,
        no_spr_csv=app.report.no_spr_csv,
        compare_csv=app.report.compare_csv,
        compare_policy_csv=app.report.compare_policy_csv,
        output_dir=app.report.output_dir,
        ber_metric_mode=app.report.ber_metric_mode,
        target_snr_for_gain_plot=app.report.target_snr_for_gain_plot,
    )
    out = run_report_aggregation(cfg)
    print(f"summary_table_csv: {out['summary_table_csv']}")
    print(f"report_summary_json: {out['report_summary_json']}")
    print(f"ber_vs_snr_png: {out['ber_vs_snr_png']}")
    print(f"ber_vs_esn0_png: {out['ber_vs_esn0_png']}")
    print(f"gain_vs_threshold_png: {out['gain_vs_threshold_png']}")
    if app.manifest.enabled:
        manifest_cfg = ManifestConfig(
            enabled=app.manifest.enabled,
            output_dir=app.manifest.output_dir,
            project_name=app.manifest.project_name,
            include_git_commit=app.manifest.include_git_commit,
            include_config_snapshot=app.manifest.include_config_snapshot,
        )
        report_manifest = create_run_manifest(
            task=cfg.task,
            config_path=config_path,
            config_snapshot={
                "report": dict(app.report.__dict__),
            },
            runtime_meta={
                "seed": app.simulation.seed,
                "decoder_type": app.simulation.decoder_type,
                "iter_num": app.simulation.iter_num,
                "device": app.simulation.device,
                "dtype": app.ibdd.dtype,
            },
            artifact_inputs=[cfg.no_spr_csv, cfg.compare_csv, cfg.compare_policy_csv],
            artifact_outputs=[
                out["summary_table_csv"],
                out["report_summary_json"],
                out["ber_vs_snr_png"],
                out["ber_vs_esn0_png"],
                out["gain_vs_threshold_png"],
            ],
            checkpoint_path=None,
            manifest_config=manifest_cfg,
        )
        upstream = []
        for p in Path(manifest_cfg.output_dir).glob("manifest_*.json"):
            try:
                upstream.append(load_run_manifest(p))
            except Exception:
                continue
        linked = link_report_to_runs(report_manifest, upstream)
        manifest_path = write_run_manifest(linked, output_dir=manifest_cfg.output_dir)
        print(f"manifest_json: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
