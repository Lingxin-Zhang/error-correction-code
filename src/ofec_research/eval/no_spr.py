from __future__ import annotations

"""
No-SPR 基线评测主链路（研究版）：
OFEC encode -> 16QAM -> AWGN -> hard decision -> HD-only iBDD。
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ofec_research.component_code import (
    ComponentCode,
    PlaceholderEBCH256239Adapter,
    get_component_code_build_meta,
)
from ofec_research.config import snr_db_to_esn0_db
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import OFECConfig, OFECEncoder


@dataclass(frozen=True)
class EvalConfig:
    task: str
    decoder_type: str
    iter_num: int
    snr_db_list: list[float]
    frames_per_snr: int
    seed: int
    min_frames_per_snr: int | None = None
    max_frames_per_snr: int | None = None
    stop_by_error_count: int | None = None
    device: str = "cpu"
    dtype: str = "uint8"
    bits_per_symbol: int = 4
    code_rate: float = 0.8
    artifacts_dir: str = "artifacts/eval_no_spr"


@dataclass(frozen=True)
class EvalPointResult:
    task: str
    decoder_type: str
    iter_num: int
    snr_db: float
    esn0_db: float
    seed: int
    timestamp: str
    backend_requested: str
    backend_active: str
    total_bits: int
    pre_errors: int
    post_errors: int
    pre_fec_ber: float
    post_fec_ber: float
    frame_count: int
    frame_errors: int
    frame_error_rate: float
    stop_reason: str


@dataclass(frozen=True)
class EvalRunResult:
    config: EvalConfig
    points: list[EvalPointResult]
    summary: dict[str, Any]


def compute_ber(error_count: int, total_bits: int) -> float:
    if total_bits <= 0:
        raise ValueError("total_bits must be > 0")
    return float(error_count / total_bits)


def _frame_seed(base_seed: int, snr_idx: int, frame_idx: int) -> int:
    return int(base_seed + 1_000_003 * snr_idx + 9_973 * frame_idx)


def _bits_to_16qam_symbols(bits: NDArray[np.uint8]) -> NDArray[np.complex64]:
    if bits.ndim != 1:
        raise ValueError("bits must be 1-D")
    if bits.size % 4 != 0:
        raise ValueError(f"bits length must be divisible by 4 for 16QAM, got {bits.size}")
    # 4bit 一组映射一个 16QAM 符号：前两位走 I 路，后两位走 Q 路。
    b = bits.reshape(-1, 4).astype(np.uint8)

    # 采用 Gray 映射：00->-3, 01->-1, 11->+1, 10->+3
    i = _pair_to_level(b[:, 0], b[:, 1])
    q = _pair_to_level(b[:, 2], b[:, 3])
    # 除以 sqrt(10) 做平均符号能量归一化（Es≈1）
    symbols = (i + 1j * q) / np.sqrt(10.0)
    return symbols.astype(np.complex64)


def _pair_to_level(msb: NDArray[np.uint8], lsb: NDArray[np.uint8]) -> NDArray[np.float32]:
    out = np.empty(msb.shape[0], dtype=np.float32)
    mask_00 = (msb == 0) & (lsb == 0)
    mask_01 = (msb == 0) & (lsb == 1)
    mask_11 = (msb == 1) & (lsb == 1)
    mask_10 = (msb == 1) & (lsb == 0)
    out[mask_00] = -3.0
    out[mask_01] = -1.0
    out[mask_11] = 1.0
    out[mask_10] = 3.0
    return out


def _add_awgn(symbols: NDArray[np.complex64], snr_db: float, rng: np.random.Generator) -> NDArray[np.complex64]:
    snr_linear = 10.0 ** (snr_db / 10.0)
    # 复高斯噪声：每个实/虚分量方差为 1/(2*SNR)
    noise_sigma = np.sqrt(1.0 / (2.0 * snr_linear))
    noise_re = rng.normal(0.0, noise_sigma, size=symbols.shape)
    noise_im = rng.normal(0.0, noise_sigma, size=symbols.shape)
    noisy = symbols + (noise_re + 1j * noise_im)
    return noisy.astype(np.complex64)


def _hard_demod_16qam(symbols: NDArray[np.complex64]) -> NDArray[np.uint8]:
    # 先反归一化回到 {-3,-1,+1,+3} 附近，再按阈值硬判决。
    x = symbols.real * np.sqrt(10.0)
    y = symbols.imag * np.sqrt(10.0)
    i0, i1 = _level_to_pair(x)
    q0, q1 = _level_to_pair(y)
    out = np.empty(symbols.size * 4, dtype=np.uint8)
    out[0::4] = i0
    out[1::4] = i1
    out[2::4] = q0
    out[3::4] = q1
    return out


def _level_to_pair(v: NDArray[np.float32]) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    b0 = np.zeros(v.shape[0], dtype=np.uint8)
    b1 = np.zeros(v.shape[0], dtype=np.uint8)
    m0 = v < -2.0
    m1 = (v >= -2.0) & (v < 0.0)
    m2 = (v >= 0.0) & (v < 2.0)
    m3 = v >= 2.0
    b0[m0], b1[m0] = 0, 0
    b0[m1], b1[m1] = 0, 1
    b0[m2], b1[m2] = 1, 1
    b0[m3], b1[m3] = 1, 0
    return b0, b1


def run_no_spr_sweep(
    *,
    eval_config: EvalConfig,
    ofec_config: OFECConfig,
    component_code: ComponentCode | None = None,
) -> EvalRunResult:
    if eval_config.frames_per_snr <= 0:
        raise ValueError("frames_per_snr must be > 0")
    if len(eval_config.snr_db_list) == 0:
        raise ValueError("snr_db_list must not be empty")
    min_frames = (
        eval_config.frames_per_snr
        if eval_config.min_frames_per_snr is None
        else int(eval_config.min_frames_per_snr)
    )
    max_frames = (
        eval_config.frames_per_snr
        if eval_config.max_frames_per_snr is None
        else int(eval_config.max_frames_per_snr)
    )
    if min_frames <= 0:
        raise ValueError("min_frames_per_snr must be > 0")
    if max_frames < min_frames:
        raise ValueError("max_frames_per_snr must be >= min_frames_per_snr")
    if eval_config.stop_by_error_count is not None and eval_config.stop_by_error_count <= 0:
        raise ValueError("stop_by_error_count must be > 0 when set")

    comp = component_code if component_code is not None else PlaceholderEBCH256239Adapter()
    build_meta = get_component_code_build_meta(comp)
    backend_requested = str(build_meta.get("requested_backend", "direct"))
    backend_active = str(build_meta.get("active_backend", type(comp).__name__))
    encoder = OFECEncoder(config=ofec_config, component_code=comp)
    runner = IBDDRunner(component_code=comp, mapping_B=ofec_config.B, mapping_N=ofec_config.N)

    points: list[EvalPointResult] = []
    timestamp = datetime.now(timezone.utc).isoformat()

    # 逐 SNR 点统计 BER/FER。
    for snr_idx, snr_db in enumerate(eval_config.snr_db_list):
        total_bits = 0
        pre_errors = 0
        post_errors = 0
        frame_errors = 0

        frame_count = 0
        stop_reason = "max_frames_reached"
        # 每个 SNR 点做多帧仿真并累计统计。
        for frame_idx in range(max_frames):
            frame_rng = np.random.default_rng(_frame_seed(eval_config.seed, snr_idx, frame_idx))
            # 1) 生成信息比特并做 OFEC 编码（研究版先用 BxN 平面参与调制）
            info = frame_rng.integers(
                0, 2, size=(ofec_config.B, ofec_config.N), dtype=np.uint8
            )
            encoded = encoder.encode(info)

            # 2) 16QAM 调制 -> 3) AWGN -> 4) 硬判决解调
            tx_bits = encoded.info_bits_matrix.reshape(-1)
            tx_symbols = _bits_to_16qam_symbols(tx_bits)
            rx_symbols = _add_awgn(tx_symbols, snr_db=snr_db, rng=frame_rng)
            rx_bits = _hard_demod_16qam(rx_symbols).reshape(ofec_config.B, ofec_config.N)

            # pre-FEC BER: 解调后直接和原始信息比特比
            pre_bit_errors = int(np.sum(rx_bits != info))
            pre_errors += pre_bit_errors

            # 5) HD-only iBDD
            ibdd_result = runner.run(
                encoded_block=encoded,
                config=IBDDConfig(
                    iter_num=eval_config.iter_num,
                    seed=eval_config.seed,
                    decoder_type=eval_config.decoder_type,
                    device=eval_config.device,
                    dtype=eval_config.dtype,
                ),
                initial_hard_bits=rx_bits,
            )

            # post-FEC BER: iBDD 输出和原始信息比特比
            post_bit_errors = int(np.sum(ibdd_result.hard_bits_after != info))
            post_errors += post_bit_errors
            frame_errors += int(post_bit_errors > 0)
            total_bits += int(info.size)
            frame_count += 1
            if (
                frame_count >= min_frames
                and eval_config.stop_by_error_count is not None
                and post_errors >= eval_config.stop_by_error_count
            ):
                stop_reason = "post_error_target_reached"
                break

        point = EvalPointResult(
            task=eval_config.task,
            decoder_type=eval_config.decoder_type,
            iter_num=eval_config.iter_num,
            snr_db=float(snr_db),
            esn0_db=float(
                snr_db_to_esn0_db(
                    snr_db=float(snr_db),
                    bits_per_symbol=eval_config.bits_per_symbol,
                    code_rate=eval_config.code_rate,
                )
            ),
            seed=eval_config.seed,
            timestamp=timestamp,
            backend_requested=backend_requested,
            backend_active=backend_active,
            total_bits=total_bits,
            pre_errors=pre_errors,
            post_errors=post_errors,
            pre_fec_ber=compute_ber(pre_errors, total_bits),
            post_fec_ber=compute_ber(post_errors, total_bits),
            frame_count=frame_count,
            frame_errors=frame_errors,
            frame_error_rate=float(frame_errors / frame_count),
            stop_reason=stop_reason,
        )
        points.append(point)

    summary = {
        "task": eval_config.task,
        "decoder_type": eval_config.decoder_type,
        "iter_num": eval_config.iter_num,
        "seed": eval_config.seed,
        "min_frames_per_snr": min_frames,
        "max_frames_per_snr": max_frames,
        "stop_by_error_count": eval_config.stop_by_error_count,
        "timestamp": timestamp,
        "point_count": len(points),
    }
    return EvalRunResult(config=eval_config, points=points, summary=summary)


def export_no_spr_results(
    run_result: EvalRunResult,
    *,
    artifacts_dir: Path | str | None = None,
) -> dict[str, Path]:
    out_dir = (
        Path(run_result.config.artifacts_dir)
        if artifacts_dir is None
        else Path(artifacts_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "curve_points.csv"
    rows = [asdict(p) for p in run_result.points]
    fieldnames = [
        "task",
        "decoder_type",
        "iter_num",
        "snr_db",
        "esn0_db",
        "seed",
        "timestamp",
        "backend_requested",
        "backend_active",
        "total_bits",
        "pre_errors",
        "post_errors",
        "pre_fec_ber",
        "post_fec_ber",
        "frame_count",
        "frame_errors",
        "frame_error_rate",
        "stop_reason",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary_payload = dict(run_result.summary)
    summary_payload["points"] = rows
    summary_path = out_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "curve_points_csv": csv_path,
        "run_summary_json": summary_path,
    }


# TODO(research-simplification): current evaluation uses a simplified OFEC transmit
# representation that modulates `B x N` hard bits only; full coded stream waveform
# modeling is deferred.
# TODO(standard-gap): 16QAM/AWGN/noise normalization and BER accounting are baseline
# research settings and are not yet aligned to standards-grade OIF/OpenROADM setup.
