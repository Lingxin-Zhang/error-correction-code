from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .base import BDDStatus, ComponentCode


@dataclass(frozen=True)
class EBCHVectorCaseResult:
    case_name: str
    passed: bool
    details: str


@dataclass(frozen=True)
class EBCHVectorSuiteReport:
    passed: bool
    total_cases: int
    failed_cases: int
    results: list[EBCHVectorCaseResult]


def _deterministic_info_bits(k: int) -> NDArray[np.uint8]:
    idx = np.arange(k, dtype=np.uint16)
    return (((idx * 7 + 3) % 11) < 5).astype(np.uint8)


def _bits_to_hex(bits: NDArray[np.uint8]) -> str:
    payload = "".join(str(int(x)) for x in bits.tolist())
    if len(payload) % 4 != 0:
        payload = payload + ("0" * (4 - len(payload) % 4))
    return "".join(
        f"{int(payload[i:i+4], 2):x}" for i in range(0, len(payload), 4)
    )


def _build_expected_vectors() -> dict[str, object]:
    # Fixed research vectors generated once from the current OIF mainline
    # real_ebch adapter and used as bit-exact regression checks.
    # TODO(standard-gap): replace with official OIF conformance vectors when available.
    return {
        "codeword_hex": "92d25a4b49692d25a4b49692d25a4b49692d25a4b49692d25a4b49692d2508a9",
        "decode_cases": [
            {
                "name": "valid",
                "flips": [],
                "status": BDDStatus.VALID_CODEWORD,
                "error_positions": [],
            },
            {
                "name": "single_body_start",
                "flips": [0],
                "status": BDDStatus.CORRECTED,
                "error_positions": [0],
            },
            {
                "name": "single_extension",
                "flips": [255],
                "status": BDDStatus.CORRECTED,
                "error_positions": [255],
            },
            {
                "name": "double_body",
                "flips": [5, 140],
                "status": BDDStatus.CORRECTED,
                "error_positions": [5, 140],
            },
            {
                "name": "boundary_238_239",
                "flips": [238, 239],
                "status": BDDStatus.CORRECTED,
                "error_positions": [238, 239],
            },
            {
                "name": "triple_failure",
                "flips": [0, 1, 3],
                "status": BDDStatus.DECODE_FAILURE,
                "error_positions": [],
            },
        ],
    }


def run_research_oif_ebch_vector_suite(codec: ComponentCode) -> EBCHVectorSuiteReport:
    expected = _build_expected_vectors()
    results: list[EBCHVectorCaseResult] = []

    if int(codec.n) != 256 or int(codec.k) != 239:
        results.append(
            EBCHVectorCaseResult(
                case_name="param_check",
                passed=False,
                details=f"codec must be (n,k)=(256,239), got ({codec.n},{codec.k})",
            )
        )
        return EBCHVectorSuiteReport(
            passed=False,
            total_cases=1,
            failed_cases=1,
            results=results,
        )

    info = _deterministic_info_bits(codec.k)
    codeword = codec.encode(info)
    actual_hex = _bits_to_hex(codeword)
    expected_hex = str(expected["codeword_hex"])
    if actual_hex == expected_hex:
        results.append(
            EBCHVectorCaseResult(
                case_name="encode_bit_exact",
                passed=True,
                details="codeword hex matches expected vector",
            )
        )
    else:
        results.append(
            EBCHVectorCaseResult(
                case_name="encode_bit_exact",
                passed=False,
                details=f"codeword hex mismatch: expected={expected_hex}, actual={actual_hex}",
            )
        )

    decode_cases = list(expected["decode_cases"])
    for case in decode_cases:
        case_name = str(case["name"])
        rx = codeword.copy()
        flips = [int(x) for x in case["flips"]]
        for idx in flips:
            rx[idx] ^= 1
        decoded, status, err_locs, _ = codec.bdd_decode(rx)
        expected_status = case["status"]
        expected_err_locs = sorted(int(x) for x in case["error_positions"])
        status_ok = status == expected_status
        err_ok = sorted(int(x) for x in err_locs) == expected_err_locs
        if status == BDDStatus.DECODE_FAILURE:
            info_ok = True
        else:
            info_ok = np.array_equal(decoded, info)
        passed = status_ok and err_ok and info_ok
        details = (
            f"status={status.value}, expected={expected_status.value}, "
            f"errors={sorted(int(x) for x in err_locs)}, expected_errors={expected_err_locs}, "
            f"info_ok={info_ok}"
        )
        results.append(
            EBCHVectorCaseResult(
                case_name=case_name,
                passed=passed,
                details=details,
            )
        )

    failed = sum(1 for x in results if not x.passed)
    return EBCHVectorSuiteReport(
        passed=failed == 0,
        total_cases=len(results),
        failed_cases=failed,
        results=results,
    )
