from __future__ import annotations

import json

import numpy as np

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.mining import (
    MiningConfig,
    build_mining_sample,
    export_mining_sample,
)
from ofec_research.ofec import OFECConfig, OFECEncoder


def _run_case(seed: int = 42):
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=seed)
    enc = OFECEncoder(config=cfg, component_code=comp)
    info = enc.generate_random_info_bits()
    encoded = enc.encode(info)

    initial_hard = encoded.info_bits_matrix.copy()
    rng = np.random.default_rng(seed)
    for _ in range(6):
        r = int(rng.integers(0, cfg.B))
        c = int(rng.integers(0, cfg.N))
        initial_hard[r, c] ^= 1

    runner = IBDDRunner(component_code=comp, mapping_B=cfg.B, mapping_N=cfg.N)
    result = runner.run(
        encoded_block=encoded,
        config=IBDDConfig(iter_num=5, seed=seed, decoder_type="ibdd_hd_only"),
        initial_hard_bits=initial_hard,
    )
    return cfg, encoded, result


def test_bit_level_labels_shape_and_values():
    cfg, encoded, result = _run_case(seed=7)
    sample = build_mining_sample(
        encoded_block=encoded,
        ibdd_result=result,
        config=MiningConfig(task="residual_stall_mining", seed=7),
        decoder_type="ibdd_hd_only",
        snr_db=8.0,
        esn0_db=2.95,
    )
    assert sample.corrected_mask.shape == (cfg.B, cfg.N)
    assert sample.unresolved_mask.shape == (cfg.B, cfg.N)
    assert sample.normal_mask.shape == (cfg.B, cfg.N)
    assert set(np.unique(sample.corrected_mask)).issubset({0, 1})
    assert set(np.unique(sample.unresolved_mask)).issubset({0, 1})
    assert set(np.unique(sample.normal_mask)).issubset({0, 1})
    total = sample.corrected_mask + sample.unresolved_mask + sample.normal_mask
    assert np.all(total == 1)


def test_export_contains_required_fields(tmp_path):
    _, encoded, result = _run_case(seed=9)
    sample = build_mining_sample(
        encoded_block=encoded,
        ibdd_result=result,
        config=MiningConfig(task="residual_stall_mining", seed=9, save_dir=str(tmp_path)),
        decoder_type="ibdd_hd_only",
        snr_db=8.0,
        esn0_db=2.95,
    )
    out = export_mining_sample(sample, out_dir=tmp_path)
    data = np.load(out, allow_pickle=True)
    meta = json.loads(str(data["meta_json"]))
    for k in [
        "task",
        "decoder_type",
        "iter_num",
        "snr_db",
        "esn0_db",
        "seed",
        "sample_id",
        "timestamp",
    ]:
        assert k in meta


def test_seed_reproducibility_for_key_outputs():
    _, encoded1, result1 = _run_case(seed=33)
    _, encoded2, result2 = _run_case(seed=33)
    s1 = build_mining_sample(
        encoded_block=encoded1,
        ibdd_result=result1,
        config=MiningConfig(task="residual_stall_mining", seed=33),
        decoder_type="ibdd_hd_only",
        snr_db=8.0,
        esn0_db=2.95,
    )
    s2 = build_mining_sample(
        encoded_block=encoded2,
        ibdd_result=result2,
        config=MiningConfig(task="residual_stall_mining", seed=33),
        decoder_type="ibdd_hd_only",
        snr_db=8.0,
        esn0_db=2.95,
    )
    assert s1.sample_id == s2.sample_id
    assert np.array_equal(s1.corrected_mask, s2.corrected_mask)
    assert np.array_equal(s1.unresolved_mask, s2.unresolved_mask)


def test_corrected_count_is_bounded_by_ibdd_corrected_events():
    _, encoded, result = _run_case(seed=12)
    sample = build_mining_sample(
        encoded_block=encoded,
        ibdd_result=result,
        config=MiningConfig(task="residual_stall_mining", seed=12),
        decoder_type="ibdd_hd_only",
        snr_db=8.0,
        esn0_db=2.95,
    )
    corrected_events = sum(int(x["corrected_total"]) for x in result.per_iter_status_stats)
    corrected_bits = int(sample.corrected_mask.sum())
    assert corrected_bits <= corrected_events
