from __future__ import annotations

import argparse
from pathlib import Path

from ofec_research.component_code import (
    ComponentCodeConfig,
    build_component_code,
    get_component_code_build_meta,
)
from ofec_research.config import load_app_config
from ofec_research.ibdd import IBDDConfig
from ofec_research.mining import FailedMiningBatchConfig, run_failed_sample_mining_batch
from ofec_research.ofec import OFECConfig


def _parse_snr_list(raw: str) -> list[float]:
    out: list[float] = []
    for x in raw.split(","):
        s = x.strip()
        if not s:
            continue
        out.append(float(s))
    if len(out) == 0:
        raise ValueError("snr-db-list must not be empty")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch mine iBDD failed samples for CNN training.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default="artifacts/mining_failed_batch")
    parser.add_argument("--snr-db-list", default="6.0,8.0,10.0")
    parser.add_argument("--target-failed-per-snr", type=int, default=10)
    parser.add_argument("--max-frames-per-snr", type=int, default=200)
    parser.add_argument("--min-post-error-bits", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    app = load_app_config(Path(args.config))
    component = build_component_code(
        ComponentCodeConfig(
            backend=app.component_code.backend,
            strict_backend=app.component_code.strict_backend,
            device=app.component_code.device,
            dtype=app.component_code.dtype,
        )
    )
    ofec_cfg = OFECConfig(
        component_n=app.ofec.component_n,
        component_k=app.ofec.component_k,
        component_t=app.ofec.component_t,
        B=app.ofec.B,
        N=app.ofec.N,
        standard_profile=app.ofec.standard_profile,
        seed=args.seed,
        dtype=app.ofec.dtype,
        device=app.ofec.device,
    )
    ibdd_cfg = IBDDConfig(
        iter_num=app.ibdd.iter_num,
        seed=args.seed,
        decoder_type=app.ibdd.decoder_type,
        device=app.ibdd.device,
        dtype=app.ibdd.dtype,
        early_stop_no_correction=app.ibdd.early_stop_no_correction,
    )
    failed_cfg = FailedMiningBatchConfig(
        task="failed_sample_mining",
        snr_db_list=_parse_snr_list(args.snr_db_list),
        target_failed_per_snr=int(args.target_failed_per_snr),
        max_frames_per_snr=int(args.max_frames_per_snr),
        min_post_error_bits=int(args.min_post_error_bits),
        seed=int(args.seed),
        output_dir=str(args.output_dir),
        bits_per_symbol=app.simulation.bits_per_symbol,
        code_rate=app.simulation.code_rate,
        dtype=app.ofec.dtype,
        device=app.ofec.device,
    )
    result = run_failed_sample_mining_batch(
        config=failed_cfg,
        ofec_config=ofec_cfg,
        ibdd_config=ibdd_cfg,
        component_code=component,
    )
    meta = get_component_code_build_meta(component)
    print(
        "component_backend: "
        f"requested={meta.get('requested_backend', 'n/a')}, "
        f"active={meta.get('active_backend', 'n/a')}"
    )
    print(f"exported_samples: {result.total_exported}")
    print(f"index_csv: {result.index_csv_path}")
    print(f"summary_json: {result.summary_json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
