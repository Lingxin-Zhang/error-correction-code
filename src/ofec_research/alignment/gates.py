from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from ofec_research.component_code import (
    ComponentCode,
    RealEBCH256239Adapter,
    run_research_oif_ebch_vector_suite,
)
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import (
    OFECConfig,
    OFECEncoder,
    validate_double_coverage,
    validate_oif_clause_mapping_and_output_order,
)


def _ebch_vector_consistency_gate(component_code: ComponentCode) -> AlignmentGateResult:
    if not isinstance(component_code, RealEBCH256239Adapter):
        return AlignmentGateResult(
            gate_name="ebch_vector_consistency_gate",
            passed=True,
            fail_reason=None,
            details={
                "skipped": True,
                "reason": "vector gate only enforced for real_ebch backend",
            },
        )

    report = run_research_oif_ebch_vector_suite(component_code)
    fail_reason = None
    if not report.passed:
        first_fail = next((x for x in report.results if not x.passed), None)
        fail_reason = first_fail.details if first_fail is not None else "unknown vector mismatch"
    return AlignmentGateResult(
        gate_name="ebch_vector_consistency_gate",
        passed=report.passed,
        fail_reason=fail_reason,
        details={
            "skipped": False,
            "total_cases": report.total_cases,
            "failed_cases": report.failed_cases,
        },
    )


@dataclass(frozen=True)
class AlignmentGateResult:
    gate_name: str
    passed: bool
    fail_reason: str | None
    details: dict[str, Any]


@dataclass(frozen=True)
class AlignmentReport:
    all_passed: bool
    timestamp: str
    results: list[AlignmentGateResult]
    meta: dict[str, Any]


@dataclass(frozen=True)
class AlignmentConfig:
    enabled: bool = True
    fail_on_error: bool = False
    output_path: str = "artifacts/alignment/alignment_report.json"


def _component_params_gate(component_code: ComponentCode) -> AlignmentGateResult:
    expected_n = 256
    expected_k = 239
    actual_n = int(component_code.n)
    actual_k = int(component_code.k)
    passed = (actual_n == expected_n) and (actual_k == expected_k)
    return AlignmentGateResult(
        gate_name="component_params_gate",
        passed=passed,
        fail_reason=None if passed else f"expected (n,k)=({expected_n},{expected_k}), got ({actual_n},{actual_k})",
        details={
            "expected_n": expected_n,
            "expected_k": expected_k,
            "actual_n": actual_n,
            "actual_k": actual_k,
        },
    )


def _ofec_mapping_gate(ofec_config: OFECConfig, component_code: ComponentCode) -> AlignmentGateResult:
    try:
        encoder = OFECEncoder(config=ofec_config, component_code=component_code)
    except Exception as exc:
        return AlignmentGateResult(
            gate_name="ofec_mapping_gate",
            passed=False,
            fail_reason=f"failed to build OFECEncoder: {exc}",
            details={},
        )
    report = validate_double_coverage(encoder.mapping)
    counts = list(report.coverage_count.values())
    two_count_ok = all(v == 2 for v in counts)
    row_cardinality_ok = all(
        len(encoder.mapping.component_to_bits[("row", r)]) == ofec_config.N
        for r in range(ofec_config.B)
    )
    col_cardinality_ok = all(
        len(encoder.mapping.component_to_bits[("col", c)]) == ofec_config.B
        for c in range(ofec_config.N)
    )
    passed = report.ok and two_count_ok and row_cardinality_ok and col_cardinality_ok
    fail_reason = None
    if not passed:
        if not report.ok and len(report.details) > 0:
            fail_reason = report.details[0]
        elif not two_count_ok:
            fail_reason = "coverage count check failed (expected all bits to be covered exactly twice)"
        elif not row_cardinality_ok:
            fail_reason = "row cardinality check failed"
        else:
            fail_reason = "col cardinality check failed"
    return AlignmentGateResult(
        gate_name="ofec_mapping_gate",
        passed=passed,
        fail_reason=fail_reason,
        details={
            "total_bits": report.total_bits,
            "bad_bit_count": len(report.bad_bit_ids),
            "row_cardinality_ok": row_cardinality_ok,
            "col_cardinality_ok": col_cardinality_ok,
            "coverage_count_min": int(min(counts)) if counts else 0,
            "coverage_count_max": int(max(counts)) if counts else 0,
        },
    )


def _ofec_clause_mapping_output_order_gate(
    ofec_config: OFECConfig, component_code: ComponentCode
) -> AlignmentGateResult:
    try:
        encoder = OFECEncoder(config=ofec_config, component_code=component_code)
        rng = np.random.default_rng(ofec_config.seed)
        info = rng.integers(0, 2, size=(ofec_config.B, ofec_config.N), dtype=np.uint8)
        encoded = encoder.encode(info)
        report = validate_oif_clause_mapping_and_output_order(
            mapping=encoder.mapping,
            encoded_block=encoded,
            component_n=int(component_code.n),
        )
    except Exception as exc:
        return AlignmentGateResult(
            gate_name="ofec_clause_mapping_output_order_gate",
            passed=False,
            fail_reason=f"failed to validate clause mapping/output order: {exc}",
            details={},
        )
    fail_reason = None if report.ok else (report.details[0] if report.details else "clause check failed")
    return AlignmentGateResult(
        gate_name="ofec_clause_mapping_output_order_gate",
        passed=report.ok,
        fail_reason=fail_reason,
        details={
            "total_bits": report.total_bits,
            "total_stream_bits": report.total_stream_bits,
            "bad_bit_count": len(report.bad_bit_ids),
            "bad_stream_index_count": len(report.bad_indices),
        },
    )


def _ibdd_status_conservation_gate(
    *,
    ofec_config: OFECConfig,
    component_code: ComponentCode,
    decoder_type: str,
    iter_num: int,
    seed: int,
    device: str,
    dtype: str,
) -> AlignmentGateResult:
    try:
        encoder = OFECEncoder(config=ofec_config, component_code=component_code)
        rng = np.random.default_rng(seed)
        info = rng.integers(0, 2, size=(ofec_config.B, ofec_config.N), dtype=np.uint8)
        encoded = encoder.encode(info)
        hard = info.copy()
        flip_num = min(8, hard.size)
        flip_idx = rng.choice(hard.size, size=flip_num, replace=False)
        hard.reshape(-1)[flip_idx] ^= 1
        result = IBDDRunner(
            component_code=component_code,
            mapping_B=ofec_config.B,
            mapping_N=ofec_config.N,
        ).run(
            encoded_block=encoded,
            config=IBDDConfig(
                iter_num=max(1, iter_num),
                seed=seed,
                decoder_type=decoder_type,
                device=device,
                dtype=dtype,
            ),
            initial_hard_bits=hard,
        )
    except Exception as exc:
        return AlignmentGateResult(
            gate_name="ibdd_status_conservation_gate",
            passed=False,
            fail_reason=f"failed to run iBDD conservation check: {exc}",
            details={},
        )

    per_iter_ok = True
    fail_reason: str | None = None
    for x in result.per_iter_status_stats:
        row_sum = int(sum(x["row"].values()))
        col_sum = int(sum(x["col"].values()))
        if row_sum != ofec_config.B:
            per_iter_ok = False
            fail_reason = f"iter={x['iter_idx']} row status sum={row_sum}, expected {ofec_config.B}"
            break
        if col_sum != ofec_config.N:
            per_iter_ok = False
            fail_reason = f"iter={x['iter_idx']} col status sum={col_sum}, expected {ofec_config.N}"
            break

    total_row = int(sum(result.total_status_stats["row"].values()))
    total_col = int(sum(result.total_status_stats["col"].values()))
    expected_row = int(result.executed_iters * ofec_config.B)
    expected_col = int(result.executed_iters * ofec_config.N)
    total_ok = (total_row == expected_row) and (total_col == expected_col)
    if fail_reason is None and not total_ok:
        fail_reason = (
            f"total status sum mismatch: row={total_row}/{expected_row}, "
            f"col={total_col}/{expected_col}"
        )

    passed = per_iter_ok and total_ok
    return AlignmentGateResult(
        gate_name="ibdd_status_conservation_gate",
        passed=passed,
        fail_reason=fail_reason,
        details={
            "executed_iters": result.executed_iters,
            "row_total": total_row,
            "col_total": total_col,
            "row_expected": expected_row,
            "col_expected": expected_col,
            "stopped_early": result.stopped_early,
        },
    )


def run_alignment_gates(
    *,
    component_code: ComponentCode,
    ofec_config: OFECConfig,
    decoder_type: str,
    iter_num: int,
    seed: int,
    device: str = "cpu",
    dtype: str = "uint8",
) -> AlignmentReport:
    results = [
        _ebch_vector_consistency_gate(component_code),
        _component_params_gate(component_code),
        _ofec_mapping_gate(ofec_config, component_code),
        _ofec_clause_mapping_output_order_gate(ofec_config, component_code),
        _ibdd_status_conservation_gate(
            ofec_config=ofec_config,
            component_code=component_code,
            decoder_type=decoder_type,
            iter_num=iter_num,
            seed=seed,
            device=device,
            dtype=dtype,
        ),
    ]
    return AlignmentReport(
        all_passed=all(r.passed for r in results),
        timestamp=datetime.now(timezone.utc).isoformat(),
        results=results,
        meta={
            "decoder_type": decoder_type,
            "iter_num": iter_num,
            "seed": seed,
            "device": device,
            "dtype": dtype,
            "component_n": int(component_code.n),
            "component_k": int(component_code.k),
            "B": int(ofec_config.B),
            "N": int(ofec_config.N),
        },
    )


def write_alignment_report(report: AlignmentReport, *, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# TODO(standard-gap): replace research fixed eBCH vectors with official OIF
# conformance vectors from an independent backend.
# TODO(research-simplification): current iBDD conservation gate validates count
# invariants only and does not yet validate deep semantic equivalence to OIF/OpenROADM.
