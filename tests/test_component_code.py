import numpy as np

from ofec_research.component_code import (
    BDDStatus,
    ComponentCode,
    PlaceholderEBCH256239Adapter,
)


def test_bdd_status_has_three_required_states():
    assert BDDStatus.VALID_CODEWORD.value == "valid_codeword"
    assert BDDStatus.CORRECTED.value == "corrected"
    assert BDDStatus.DECODE_FAILURE.value == "decode_failure"


def test_adapter_implements_component_code_interface():
    codec = PlaceholderEBCH256239Adapter()
    assert isinstance(codec, ComponentCode)


def test_bdd_decode_valid_codeword_state():
    codec = PlaceholderEBCH256239Adapter()
    info = np.zeros(codec.k, dtype=np.uint8)
    codeword = codec.encode(info)
    decoded, status, error_locations, meta = codec.bdd_decode(codeword.copy())
    assert status == BDDStatus.VALID_CODEWORD
    assert error_locations == []
    assert decoded.shape[0] == codec.k
    assert meta["corrected_error_count"] == 0


def test_bdd_decode_corrected_state_single_error():
    codec = PlaceholderEBCH256239Adapter()
    info = np.ones(codec.k, dtype=np.uint8)
    codeword = codec.encode(info)
    codeword[10] ^= 1
    decoded, status, error_locations, meta = codec.bdd_decode(codeword)
    assert status == BDDStatus.CORRECTED
    assert len(error_locations) == 1
    assert np.array_equal(decoded, info)
    assert meta["corrected_error_count"] == 1


def test_bdd_decode_failure_state():
    codec = PlaceholderEBCH256239Adapter()
    # Random vector is almost never in the single-bit syndrome lookup set.
    rng = np.random.default_rng(1234)
    status = None
    for _ in range(32):
        rx = rng.integers(0, 2, size=codec.n, dtype=np.uint8)
        _, status, _, _ = codec.bdd_decode(rx)
        if status == BDDStatus.DECODE_FAILURE:
            break
    assert status == BDDStatus.DECODE_FAILURE

