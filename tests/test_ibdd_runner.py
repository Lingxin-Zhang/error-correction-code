from __future__ import annotations

import json

import numpy as np

from ofec_research.component_code import BDDStatus, PlaceholderEBCH256239Adapter
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import OFECConfig, OFECEncoder
from ofec_research.run_metadata import write_run_metadata


def _build_encoded_block(seed: int = 11):
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=seed)
    encoder = OFECEncoder(config=cfg, component_code=comp)
    info = encoder.generate_random_info_bits()
    encoded = encoder.encode(info)
    return comp, cfg, encoded


def test_ibdd_output_shapes_and_iter_limit():
    comp, cfg, encoded = _build_encoded_block(seed=5)
    runner = IBDDRunner(component_code=comp, mapping_B=cfg.B, mapping_N=cfg.N)
    initial = encoded.info_bits_matrix.copy()
    initial[0, 0] ^= 1
    out = runner.run(
        encoded_block=encoded,
        config=IBDDConfig(iter_num=3, seed=1, decoder_type="ibdd_hd_only"),
        initial_hard_bits=initial,
    )
    assert out.hard_bits_before.shape == (cfg.B, cfg.N)
    assert out.hard_bits_after.shape == (cfg.B, cfg.N)
    assert 1 <= out.executed_iters <= 3
    assert out.failure_map.shape == (cfg.B, cfg.N)


def test_ibdd_status_stats_complete_per_iteration():
    comp, cfg, encoded = _build_encoded_block(seed=12)
    runner = IBDDRunner(component_code=comp, mapping_B=cfg.B, mapping_N=cfg.N)
    initial = encoded.info_bits_matrix.copy()
    initial[0, 0] ^= 1
    initial[1, 1] ^= 1
    out = runner.run(
        encoded_block=encoded,
        config=IBDDConfig(iter_num=4, seed=7, decoder_type="ibdd_hd_only"),
        initial_hard_bits=initial,
    )
    required = {
        BDDStatus.VALID_CODEWORD.value,
        BDDStatus.CORRECTED.value,
        BDDStatus.DECODE_FAILURE.value,
    }
    for item in out.per_iter_status_stats:
        assert required.issubset(item["row"].keys())
        assert required.issubset(item["col"].keys())
        assert sum(item["row"].values()) == cfg.B
        assert sum(item["col"].values()) == cfg.N


def test_ibdd_reproducible_with_same_seed_and_inputs():
    comp, cfg, encoded = _build_encoded_block(seed=100)
    runner = IBDDRunner(component_code=comp, mapping_B=cfg.B, mapping_N=cfg.N)
    initial = encoded.info_bits_matrix.copy()
    initial[2, 3] ^= 1
    cfg_ibdd = IBDDConfig(iter_num=5, seed=99, decoder_type="ibdd_hd_only")
    out1 = runner.run(encoded_block=encoded, config=cfg_ibdd, initial_hard_bits=initial)
    out2 = runner.run(encoded_block=encoded, config=cfg_ibdd, initial_hard_bits=initial)
    assert np.array_equal(out1.hard_bits_after, out2.hard_bits_after)
    assert out1.per_iter_status_stats == out2.per_iter_status_stats
    assert out1.stopped_early == out2.stopped_early


def test_ibdd_early_stop_when_no_correction():
    comp, cfg, encoded = _build_encoded_block(seed=22)
    runner = IBDDRunner(component_code=comp, mapping_B=cfg.B, mapping_N=cfg.N)
    out = runner.run(
        encoded_block=encoded,
        config=IBDDConfig(
            iter_num=6,
            seed=9,
            decoder_type="ibdd_hd_only",
            early_stop_no_correction=True,
        ),
        initial_hard_bits=encoded.info_bits_matrix.copy(),
    )
    assert out.stopped_early is True
    assert out.executed_iters == 1
    assert out.stop_reason == "no_correction_in_iteration"


def test_ibdd_metadata_contains_required_fields(tmp_path):
    out = write_run_metadata(
        artifacts_dir=tmp_path,
        payload={
            "task": "ibdd_hd_only",
            "decoder_type": "ibdd_hd_only",
            "iter_num": 5,
            "snr_db": 8.0,
            "esn0_db": 2.95,
            "seed": 42,
        },
    )
    data = json.loads(out.read_text(encoding="utf-8"))
    for key in [
        "task",
        "decoder_type",
        "iter_num",
        "snr_db",
        "esn0_db",
        "seed",
        "timestamp",
    ]:
        assert key in data
