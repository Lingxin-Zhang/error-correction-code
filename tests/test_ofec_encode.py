from __future__ import annotations

import json

import numpy as np

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.ofec import (
    OFECConfig,
    OFECEncoder,
    validate_double_coverage,
)
from ofec_research.run_metadata import write_run_metadata


def test_ofec_encode_output_shapes():
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=7)
    encoder = OFECEncoder(config=cfg, component_code=comp)
    info = encoder.generate_random_info_bits()
    encoded = encoder.encode(info)
    assert encoded.info_bits_matrix.shape == (cfg.B, cfg.N)
    assert encoded.row_codewords.shape == (cfg.B, comp.n)
    assert encoded.col_codewords.shape == (cfg.N, comp.n)
    assert encoded.flattened_bits.ndim == 1
    assert encoded.flattened_bits.size == cfg.B * comp.n + cfg.N * comp.n


def test_double_coverage_mapping_is_consistent():
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=99)
    encoder = OFECEncoder(config=cfg, component_code=comp)
    report = validate_double_coverage(encoder.mapping)
    assert report.ok is True
    assert report.total_bits == cfg.B * cfg.N
    assert report.bad_bit_ids == []


def test_random_generation_reproducible_with_seed():
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=42)
    encoder1 = OFECEncoder(config=cfg, component_code=comp)
    encoder2 = OFECEncoder(config=cfg, component_code=comp)
    bits1 = encoder1.generate_random_info_bits()
    bits2 = encoder2.generate_random_info_bits()
    assert np.array_equal(bits1, bits2)


def test_write_run_metadata_contains_required_fields(tmp_path):
    out = write_run_metadata(
        artifacts_dir=tmp_path,
        payload={
            "task": "ofec_encode_only",
            "decoder_type": "placeholder",
            "iter_num": 0,
            "snr_db": 0.0,
            "esn0_db": 0.0,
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

