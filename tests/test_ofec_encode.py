from __future__ import annotations

import json

import numpy as np

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.ofec import (
    OFECConfig,
    OFECEncoder,
    validate_oif_clause_mapping_and_output_order,
    render_bit_mapping,
    render_component_coverage,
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
    assert set(report.coverage_count.values()) == {2}
    coord = encoder.mapping.bit_to_oif_coord[0]
    assert coord.R == 0 and coord.C == 0 and coord.r == 0 and coord.c == 0


def test_mapping_debug_helpers_return_expected_text():
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=99)
    encoder = OFECEncoder(config=cfg, component_code=comp)
    bit_line = render_bit_mapping(encoder.mapping, bit_id=0)
    component_line = render_component_coverage(
        encoder.mapping, axis="row", component_id=0, max_examples=8
    )
    assert "bit_id=0" in bit_line
    assert "row[0]@" in bit_line and "col[0]@" in bit_line
    assert "OIF{R=0,C=0,r=0,c=0}" in bit_line
    assert "row[0] covers 128 bits" in component_line


def test_oif_clause_mapping_and_output_order_consistent():
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=13)
    encoder = OFECEncoder(config=cfg, component_code=comp)
    info = encoder.generate_random_info_bits()
    encoded = encoder.encode(info)
    report = validate_oif_clause_mapping_and_output_order(
        mapping=encoder.mapping,
        encoded_block=encoded,
        component_n=comp.n,
    )
    assert report.ok is True
    assert report.total_stream_bits == (cfg.B + cfg.N) * comp.n
    assert report.bad_indices == []


def test_oif_clause_mapping_and_output_order_detects_corruption():
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=17)
    encoder = OFECEncoder(config=cfg, component_code=comp)
    info = encoder.generate_random_info_bits()
    encoded = encoder.encode(info)
    damaged = encoded.flattened_bits.copy()
    damaged[0] ^= 1
    from ofec_research.ofec.encoder import OFECEncodedBlock

    damaged_block = OFECEncodedBlock(
        info_bits_matrix=encoded.info_bits_matrix.copy(),
        row_codewords=encoded.row_codewords.copy(),
        col_codewords=encoded.col_codewords.copy(),
        flattened_bits=damaged,
    )
    report = validate_oif_clause_mapping_and_output_order(
        mapping=encoder.mapping,
        encoded_block=damaged_block,
        component_n=comp.n,
    )
    assert report.ok is False
    assert len(report.bad_indices) >= 1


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
