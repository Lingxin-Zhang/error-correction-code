from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import OFECConfig, OFECEncoder
from ofec_research.visualization import generate_ibdd_visualization


def _build_case(seed: int = 42):
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=seed)
    enc = OFECEncoder(config=cfg, component_code=comp)
    info = enc.generate_random_info_bits()
    encoded = enc.encode(info)

    hard = encoded.info_bits_matrix.copy()
    rng = np.random.default_rng(seed)
    for _ in range(8):
        r = int(rng.integers(0, cfg.B))
        c = int(rng.integers(0, cfg.N))
        hard[r, c] ^= 1

    result = IBDDRunner(component_code=comp, mapping_B=cfg.B, mapping_N=cfg.N).run(
        encoded_block=encoded,
        config=IBDDConfig(iter_num=5, seed=seed, decoder_type="ibdd_hd_only"),
        initial_hard_bits=hard,
    )
    return encoded, result


def test_generate_ibdd_visualization_outputs_expected_files(tmp_path: Path):
    encoded, result = _build_case(seed=7)
    outputs = generate_ibdd_visualization(
        encoded_block=encoded,
        ibdd_result=result,
        out_dir=tmp_path,
        prefix="case_a",
        scale=6,
    )
    required = {
        "truth_png",
        "hard_before_png",
        "hard_after_png",
        "before_error_png",
        "after_error_png",
        "corrected_png",
        "unresolved_png",
        "failure_map_png",
        "summary_json",
    }
    assert required.issubset(outputs.keys())
    for k in required:
        assert Path(outputs[k]).exists(), f"missing output: {k}"


def test_generate_ibdd_visualization_summary_matches_bit_counts(tmp_path: Path):
    encoded, result = _build_case(seed=11)
    outputs = generate_ibdd_visualization(
        encoded_block=encoded,
        ibdd_result=result,
        out_dir=tmp_path,
        prefix="case_b",
        scale=4,
    )
    payload = json.loads(Path(outputs["summary_json"]).read_text(encoding="utf-8"))
    truth = encoded.info_bits_matrix
    before = result.hard_bits_before
    after = result.hard_bits_after
    assert payload["pre_error_bits"] == int(np.sum(before != truth))
    assert payload["post_error_bits"] == int(np.sum(after != truth))
    assert payload["decoded_success"] == (payload["post_error_bits"] == 0)
    assert payload["corrected_bits"] >= 0
    assert payload["unresolved_bits"] >= 0
