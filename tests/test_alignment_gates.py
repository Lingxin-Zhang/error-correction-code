from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ofec_research.alignment import run_alignment_gates, write_alignment_report
from ofec_research.component_code import BDDStatus, ComponentCode, PlaceholderEBCH256239Adapter
from ofec_research.ofec import OFECConfig


class _BadComponentCode(ComponentCode):
    n = 255
    k = 200

    def encode(self, info_bits: np.ndarray) -> np.ndarray:
        info = np.asarray(info_bits, dtype=np.uint8)
        out = np.zeros(self.n, dtype=np.uint8)
        out[: min(info.size, self.n)] = info[: min(info.size, self.n)]
        return out

    def bdd_decode(
        self, codeword_bits_hard: np.ndarray
    ) -> tuple[np.ndarray, BDDStatus, list[int], dict[str, Any]]:
        rx = np.asarray(codeword_bits_hard, dtype=np.uint8)
        return rx[: self.k], BDDStatus.DECODE_FAILURE, [], {"decoder_impl": "bad"}


def test_alignment_gates_pass_and_report_write(tmp_path: Path):
    report = run_alignment_gates(
        component_code=PlaceholderEBCH256239Adapter(),
        ofec_config=OFECConfig(B=16, N=128, seed=7),
        decoder_type="ibdd_hd_only",
        iter_num=2,
        seed=42,
    )
    assert report.all_passed is True
    assert len(report.results) == 5
    gate_names = {g.gate_name for g in report.results}
    assert gate_names == {
        "ebch_vector_consistency_gate",
        "component_params_gate",
        "ofec_mapping_gate",
        "ofec_clause_mapping_output_order_gate",
        "ibdd_status_conservation_gate",
    }

    out_path = write_alignment_report(report, output_path=tmp_path / "alignment.json")
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    assert len(payload["results"]) == 5


def test_alignment_gates_detect_component_param_mismatch():
    report = run_alignment_gates(
        component_code=_BadComponentCode(),
        ofec_config=OFECConfig(B=16, N=128, seed=3),
        decoder_type="ibdd_hd_only",
        iter_num=2,
        seed=3,
    )
    assert report.all_passed is False
    comp_gate = next(g for g in report.results if g.gate_name == "component_params_gate")
    assert comp_gate.passed is False
    assert "255" in (comp_gate.fail_reason or "")
