from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch

from ofec_research.component_code import ComponentCode, PlaceholderEBCH256239Adapter
from ofec_research.config import snr_db_to_esn0_db
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import OFECConfig, OFECEncoder

from .compare import _build_feature, _load_compare_model
from .no_spr import _add_awgn, _bits_to_16qam_symbols, _frame_seed, _hard_demod_16qam, compute_ber


@dataclass(frozen=True)
class ComparePolicyConfig:
    task: str
    decoder_type: str
    iter_num: int
    snr_db_list: list[float]
    min_frames_per_snr: int
    max_frames_per_snr: int
    stop_by_error_count: int | None
    seed: int
    cnn_checkpoint_path: str
    cnn_feature_mode: str
    postprocess_policy: str
    cnn_threshold_list: list[float]
    device: str = "cpu"
    dtype: str = "uint8"
    bits_per_symbol: int = 4
    code_rate: float = 0.8
    artifacts_dir: str = "artifacts/eval_compare_policy"


@dataclass(frozen=True)
class PolicyPointResult:
    task: str
    decoder_type: str
    iter_num: int
    policy: str
    threshold: float
    snr_db: float
    esn0_db: float
    seed: int
    timestamp: str
    total_bits: int
    frame_count: int
    pre_errors: int
    post_errors_ibdd: int
    post_errors_ibdd_cnn: int
    pre_fec_ber: float
    post_fec_ber_ibdd: float
    post_fec_ber_ibdd_cnn: float
    gain_abs: float
    stop_reason: str


@dataclass(frozen=True)
class ComparePolicyRunResult:
    config: ComparePolicyConfig
    points: list[PolicyPointResult]
    summary: dict[str, Any]


def _validate_policy_config(cfg: ComparePolicyConfig) -> None:
    if len(cfg.snr_db_list) == 0:
        raise ValueError("snr_db_list must not be empty")
    if len(cfg.cnn_threshold_list) == 0:
        raise ValueError("cnn_threshold_list must not be empty")
    if cfg.min_frames_per_snr <= 0:
        raise ValueError("min_frames_per_snr must be > 0")
    if cfg.max_frames_per_snr < cfg.min_frames_per_snr:
        raise ValueError("max_frames_per_snr must be >= min_frames_per_snr")
    if cfg.stop_by_error_count is not None and cfg.stop_by_error_count <= 0:
        raise ValueError("stop_by_error_count must be > 0 when provided")
    if cfg.postprocess_policy not in {"flip_all", "flip_confident"}:
        raise ValueError(
            f"unsupported postprocess_policy: {cfg.postprocess_policy}. expected one of ['flip_all', 'flip_confident']"
        )
    for th in cfg.cnn_threshold_list:
        if not (0.0 <= float(th) <= 1.0):
            raise ValueError(f"cnn_threshold must be in [0,1], got {th}")


def _predict_prob_map(
    model: torch.nn.Module,
    device: torch.device,
    *,
    hard_before: NDArray[np.uint8],
    hard_after: NDArray[np.uint8],
    feature_mode: str,
) -> NDArray[np.float32]:
    x = _build_feature(hard_before, hard_after, feature_mode)
    x_t = torch.from_numpy(x).unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x_t)
        probs = torch.sigmoid(logits)
    return probs[0, 0].detach().cpu().numpy().astype(np.float32)


def _build_flip_mask(
    prob_map: NDArray[np.float32],
    *,
    threshold: float,
    policy: str,
) -> NDArray[np.uint8]:
    if policy == "flip_all":
        return (prob_map >= 0.5).astype(np.uint8)
    if policy == "flip_confident":
        return (prob_map >= threshold).astype(np.uint8)
    raise ValueError(f"unsupported policy: {policy}")


def run_compare_policy_sweep(
    *,
    policy_config: ComparePolicyConfig,
    ofec_config: OFECConfig,
    component_code: ComponentCode | None = None,
) -> ComparePolicyRunResult:
    _validate_policy_config(policy_config)

    checkpoint_path = Path(policy_config.cnn_checkpoint_path)
    model, dev = _load_compare_model(
        checkpoint_path,
        feature_mode=policy_config.cnn_feature_mode,
        device=policy_config.device,
    )

    comp = component_code if component_code is not None else PlaceholderEBCH256239Adapter()
    encoder = OFECEncoder(config=ofec_config, component_code=comp)
    runner = IBDDRunner(component_code=comp, mapping_B=ofec_config.B, mapping_N=ofec_config.N)

    timestamp = datetime.now(timezone.utc).isoformat()
    points: list[PolicyPointResult] = []

    for snr_idx, snr_db in enumerate(policy_config.snr_db_list):
        esn0_db = float(
            snr_db_to_esn0_db(
                snr_db=float(snr_db),
                bits_per_symbol=policy_config.bits_per_symbol,
                code_rate=policy_config.code_rate,
            )
        )
        for threshold in policy_config.cnn_threshold_list:
            total_bits = 0
            frame_count = 0
            pre_errors = 0
            post_errors_ibdd = 0
            post_errors_ibdd_cnn = 0
            stop_reason = "max_frames_reached"

            for frame_idx in range(policy_config.max_frames_per_snr):
                frame_rng = np.random.default_rng(
                    _frame_seed(policy_config.seed, snr_idx, frame_idx)
                )
                info = frame_rng.integers(
                    0, 2, size=(ofec_config.B, ofec_config.N), dtype=np.uint8
                )
                encoded = encoder.encode(info)

                tx_bits = encoded.info_bits_matrix.reshape(-1)
                tx_symbols = _bits_to_16qam_symbols(tx_bits)
                rx_symbols = _add_awgn(tx_symbols, snr_db=snr_db, rng=frame_rng)
                rx_bits = _hard_demod_16qam(rx_symbols).reshape(ofec_config.B, ofec_config.N)

                pre_errors += int(np.sum(rx_bits != info))
                ibdd_result = runner.run(
                    encoded_block=encoded,
                    config=IBDDConfig(
                        iter_num=policy_config.iter_num,
                        seed=policy_config.seed,
                        decoder_type=policy_config.decoder_type,
                        device=policy_config.device,
                        dtype=policy_config.dtype,
                    ),
                    initial_hard_bits=rx_bits,
                )

                ibdd_bits = ibdd_result.hard_bits_after
                post_errors_ibdd += int(np.sum(ibdd_bits != info))

                prob_map = _predict_prob_map(
                    model=model,
                    device=dev,
                    hard_before=ibdd_result.hard_bits_before,
                    hard_after=ibdd_result.hard_bits_after,
                    feature_mode=policy_config.cnn_feature_mode,
                )
                flip_mask = _build_flip_mask(
                    prob_map,
                    threshold=float(threshold),
                    policy=policy_config.postprocess_policy,
                )
                ibdd_cnn_bits = np.bitwise_xor(ibdd_bits, flip_mask).astype(np.uint8)
                post_errors_ibdd_cnn += int(np.sum(ibdd_cnn_bits != info))

                frame_count += 1
                total_bits += int(info.size)

                if (
                    policy_config.stop_by_error_count is not None
                    and frame_count >= policy_config.min_frames_per_snr
                    and post_errors_ibdd_cnn >= policy_config.stop_by_error_count
                ):
                    stop_reason = "stop_by_error_count"
                    break

            points.append(
                PolicyPointResult(
                    task=policy_config.task,
                    decoder_type=policy_config.decoder_type,
                    iter_num=policy_config.iter_num,
                    policy=policy_config.postprocess_policy,
                    threshold=float(threshold),
                    snr_db=float(snr_db),
                    esn0_db=esn0_db,
                    seed=policy_config.seed,
                    timestamp=timestamp,
                    total_bits=total_bits,
                    frame_count=frame_count,
                    pre_errors=pre_errors,
                    post_errors_ibdd=post_errors_ibdd,
                    post_errors_ibdd_cnn=post_errors_ibdd_cnn,
                    pre_fec_ber=compute_ber(pre_errors, total_bits),
                    post_fec_ber_ibdd=compute_ber(post_errors_ibdd, total_bits),
                    post_fec_ber_ibdd_cnn=compute_ber(post_errors_ibdd_cnn, total_bits),
                    gain_abs=float(
                        compute_ber(post_errors_ibdd, total_bits)
                        - compute_ber(post_errors_ibdd_cnn, total_bits)
                    ),
                    stop_reason=stop_reason,
                )
            )

    summary = {
        "task": policy_config.task,
        "decoder_type": policy_config.decoder_type,
        "iter_num": policy_config.iter_num,
        "policy": policy_config.postprocess_policy,
        "seed": policy_config.seed,
        "timestamp": timestamp,
        "point_count": len(points),
        "cnn_checkpoint_path": str(checkpoint_path),
        "cnn_feature_mode": policy_config.cnn_feature_mode,
    }
    return ComparePolicyRunResult(config=policy_config, points=points, summary=summary)


def export_compare_policy_results(
    run_result: ComparePolicyRunResult,
    *,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Path]:
    out_dir = (
        Path(run_result.config.artifacts_dir)
        if artifacts_dir is None
        else Path(artifacts_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "policy_points.csv"
    rows = [asdict(p) for p in run_result.points]
    fieldnames = [
        "task",
        "decoder_type",
        "iter_num",
        "policy",
        "threshold",
        "snr_db",
        "esn0_db",
        "seed",
        "timestamp",
        "total_bits",
        "frame_count",
        "pre_errors",
        "post_errors_ibdd",
        "post_errors_ibdd_cnn",
        "pre_fec_ber",
        "post_fec_ber_ibdd",
        "post_fec_ber_ibdd_cnn",
        "gain_abs",
        "stop_reason",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary_payload = dict(run_result.summary)
    summary_payload["points"] = rows
    summary_path = out_dir / "policy_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "policy_points_csv": csv_path,
        "policy_summary_json": summary_path,
    }


# TODO(research-simplification): `flip_confident` currently uses raw probability
# thresholding without calibration or reliability-aware confidence shaping.
# TODO(standard-gap): low-BER stopping and postprocessing policy are research-level
# heuristics and are not yet aligned with standards-grade validation methodology.
