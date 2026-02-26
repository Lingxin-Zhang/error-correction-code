from __future__ import annotations

from pathlib import Path

import numpy as np

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.config import load_app_config
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.mining import MiningConfig, build_mining_sample, export_mining_sample
from ofec_research.ofec import OFECConfig, OFECEncoder


def main() -> int:
    app = load_app_config(Path("configs/default.yaml"))
    sim = app.simulation
    ofec_view = app.ofec
    ibdd_view = app.ibdd
    mining_view = app.mining

    component = PlaceholderEBCH256239Adapter()
    ofec_cfg = OFECConfig(
        component_n=ofec_view.component_n if ofec_view.component_n is not None else component.n,
        component_k=ofec_view.component_k if ofec_view.component_k is not None else component.k,
        component_t=ofec_view.component_t,
        B=ofec_view.B,
        N=ofec_view.N,
        seed=sim.seed,
        dtype=ofec_view.dtype,
        device=ofec_view.device,
    )
    encoder = OFECEncoder(config=ofec_cfg, component_code=component)
    info = encoder.generate_random_info_bits()
    encoded = encoder.encode(info)

    initial_hard = encoded.info_bits_matrix.copy()
    rng = np.random.default_rng(sim.seed)
    for _ in range(6):
        r = int(rng.integers(0, ofec_cfg.B))
        c = int(rng.integers(0, ofec_cfg.N))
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

    mining_cfg = MiningConfig(
        task=mining_view.task,
        seed=mining_view.seed,
        enabled=mining_view.enabled,
        save_dir=mining_view.save_dir,
        max_samples=mining_view.max_samples,
        label_policy=mining_view.label_policy,
        export_format=mining_view.export_format,
    )
    sample = build_mining_sample(
        encoded_block=encoded,
        ibdd_result=result,
        config=mining_cfg,
        decoder_type=ibdd_view.decoder_type,
        snr_db=sim.snr_db,
        esn0_db=sim.esn0_db,
    )
    out = export_mining_sample(sample, out_dir=Path(mining_cfg.save_dir))

    print(f"sample_id: {sample.sample_id}")
    print(f"corrected bits: {int(sample.corrected_mask.sum())}")
    print(f"unresolved bits: {int(sample.unresolved_mask.sum())}")
    print(f"normal bits: {int(sample.normal_mask.sum())}")
    print(f"iter_trace len: {len(sample.iter_trace)}")
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
