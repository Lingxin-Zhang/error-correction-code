from __future__ import annotations

import numpy as np

from ofec_research.component_code import (
    BDDStatus,
    RealEBCH256239Adapter,
    run_research_oif_ebch_vector_suite,
)


def test_real_ebch_encode_shape_and_binary():
    codec = RealEBCH256239Adapter()
    info = np.zeros(codec.k, dtype=np.uint8)
    cw = codec.encode(info)
    assert cw.shape == (codec.n,)
    assert np.all((cw == 0) | (cw == 1))


def test_real_ebch_bdd_valid_codeword():
    codec = RealEBCH256239Adapter()
    rng = np.random.default_rng(1)
    info = rng.integers(0, 2, size=codec.k, dtype=np.uint8)
    cw = codec.encode(info)
    decoded, status, err_locs, meta = codec.bdd_decode(cw.copy())
    assert status == BDDStatus.VALID_CODEWORD
    assert err_locs == []
    assert np.array_equal(decoded, info)
    assert meta["corrected_error_count"] == 0


def test_real_ebch_bdd_corrects_single_and_double_errors():
    codec = RealEBCH256239Adapter()
    rng = np.random.default_rng(2)
    info = rng.integers(0, 2, size=codec.k, dtype=np.uint8)
    cw = codec.encode(info)

    one_err = cw.copy()
    one_err[7] ^= 1
    d1, s1, e1, _ = codec.bdd_decode(one_err)
    assert s1 == BDDStatus.CORRECTED
    assert np.array_equal(d1, info)
    assert len(e1) >= 1

    two_err = cw.copy()
    two_err[3] ^= 1
    two_err[141] ^= 1
    d2, s2, e2, _ = codec.bdd_decode(two_err)
    assert s2 == BDDStatus.CORRECTED
    assert np.array_equal(d2, info)
    assert len(e2) >= 2


def test_real_ebch_bdd_decode_failure_on_heavy_random_error():
    codec = RealEBCH256239Adapter()
    rng = np.random.default_rng(3)
    info = rng.integers(0, 2, size=codec.k, dtype=np.uint8)
    cw = codec.encode(info)

    status = None
    for _ in range(32):
        rx = cw.copy()
        flip_idx = rng.choice(codec.n, size=9, replace=False)
        rx[flip_idx] ^= 1
        _, status, _, _ = codec.bdd_decode(rx)
        if status == BDDStatus.DECODE_FAILURE:
            break
    assert status == BDDStatus.DECODE_FAILURE


def test_real_ebch_research_oif_vector_suite_passes():
    codec = RealEBCH256239Adapter()
    report = run_research_oif_ebch_vector_suite(codec)
    assert report.passed is True
    assert report.total_cases >= 6
    assert report.failed_cases == 0


def test_real_ebch_research_oif_vector_suite_detects_encode_mismatch():
    class _BrokenReal(RealEBCH256239Adapter):
        def encode(self, info_bits: np.ndarray) -> np.ndarray:
            out = super().encode(info_bits)
            out[10] ^= 1
            return out

    codec = _BrokenReal()
    report = run_research_oif_ebch_vector_suite(codec)
    assert report.passed is False
    assert report.failed_cases >= 1
