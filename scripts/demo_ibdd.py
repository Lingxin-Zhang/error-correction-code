from __future__ import annotations

from pathlib import Path

import numpy as np

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.config import load_app_config
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import OFECConfig, OFECEncoder
from ofec_research.run_metadata import write_run_metadata


def main() -> int:
    app = load_app_config(Path("configs/default.yaml"))
    sim = app.simulation
    ofec = app.ofec
    ibdd_view = app.ibdd

    component = PlaceholderEBCH256239Adapter()
    ofec_cfg = OFECConfig(
        component_n=ofec.component_n if ofec.component_n is not None else component.n,
        component_k=ofec.component_k if ofec.component_k is not None else component.k,
        component_t=ofec.component_t,
        B=ofec.B,
        N=ofec.N,
        seed=sim.seed,
        dtype=ofec.dtype,
        device=ofec.device,
    )

    encoder = OFECEncoder(config=ofec_cfg, component_code=component)
    info = encoder.generate_random_info_bits()
    encoded = encoder.encode(info)

    initial_hard = encoded.info_bits_matrix.copy()
    rng = np.random.default_rng(sim.seed)
    flips = [(int(rng.integers(0, ofec_cfg.B)), int(rng.integers(0, ofec_cfg.N))) for _ in range(4)]
    for r, c in flips:
        initial_hard[r, c] ^= 1

    runner = IBDDRunner(component_code=component, mapping_B=ofec_cfg.B, mapping_N=ofec_cfg.N)
    result = runner.run(
        encoded_block=encoded,
        config=IBDDConfig(
            iter_num=ibdd_view.iter_num,
            seed=ibdd_view.seed,
            decoder_type=ibdd_view.decoder_type,
            early_stop_no_correction=ibdd_view.early_stop_no_correction,
            dtype=ibdd_view.dtype,
            device=ibdd_view.device,
        ),
        initial_hard_bits=initial_hard,
    )

    print(f"ibdd executed_iters: {result.executed_iters}")
    print(f"ibdd stopped_early: {result.stopped_early}")
    print(f"ibdd stop_reason: {result.stop_reason}")
    print(f"total row stats: {result.total_status_stats['row']}")
    print(f"total col stats: {result.total_status_stats['col']}")
    print(f"total overall stats: {result.total_status_stats['overall']}")
    print(f"failure_map marked bits: {int(result.failure_map.sum())}")

    out = write_run_metadata(
        artifacts_dir=Path("artifacts"),
        payload={
            "task": "ibdd_hd_only",
            "decoder_type": ibdd_view.decoder_type,
            "iter_num": ibdd_view.iter_num,
            "snr_db": sim.snr_db,
            "esn0_db": sim.esn0_db,
            "seed": ibdd_view.seed,
            "executed_iters": result.executed_iters,
            "stopped_early": result.stopped_early,
            "stop_reason": result.stop_reason,
        },
    )
    print(f"metadata written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
