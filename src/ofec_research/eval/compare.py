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

from ofec_research.cnn_v1.model import build_cnn_v1
from ofec_research.cnn_v1.train import infer_input_channels, resolve_device
from ofec_research.component_code import (
    ComponentCode,
    PlaceholderEBCH256239Adapter,
    get_component_code_build_meta,
)
from ofec_research.config import snr_db_to_esn0_db
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import OFECConfig, OFECEncoder

from .no_spr import _add_awgn, _bits_to_16qam_symbols, _frame_seed, _hard_demod_16qam, compute_ber


@dataclass(frozen=True)
class CompareEvalConfig:
    task: str
    decoder_type: str
    iter_num: int
    snr_db_list: list[float]
    frames_per_snr: int
    seed: int
    enable_cnn_postprocess: bool
    cnn_checkpoint_path: str
    cnn_threshold: float
    cnn_feature_mode: str
    device: str = "cpu"
    dtype: str = "uint8"
    bits_per_symbol: int = 4
    code_rate: float = 0.8
    artifacts_dir: str = "artifacts/eval_compare"


@dataclass(frozen=True)
class ComparePointResult:
    task: str
    decoder_type: str
    iter_num: int
    snr_db: float
    esn0_db: float
    seed: int
    timestamp: str
    backend_requested: str
    backend_active: str
    cnn_enabled: bool
    total_bits: int
    pre_errors: int
    post_errors_ibdd: int
    post_errors_ibdd_cnn: int
    pre_fec_ber: float
    post_fec_ber_ibdd: float
    post_fec_ber_ibdd_cnn: float
    gain_abs: float
    frame_count: int
    frame_errors_ibdd: int
    frame_errors_ibdd_cnn: int
    frame_error_rate_ibdd: float
    frame_error_rate_ibdd_cnn: float


@dataclass(frozen=True)
class CompareEvalRunResult:
    config: CompareEvalConfig
    points: list[ComparePointResult]
    summary: dict[str, Any]


def _build_feature(
    hard_before: NDArray[np.uint8],
    hard_after: NDArray[np.uint8],
    feature_mode: str,
) -> NDArray[np.float32]:
    before = hard_before.astype(np.float32)
    after = hard_after.astype(np.float32)
    xor = np.bitwise_xor(hard_before, hard_after).astype(np.float32)
    if feature_mode == "before_after":
        return np.stack([before, after], axis=0)
    if feature_mode == "before_after_xor":
        return np.stack([before, after, xor], axis=0)
    raise ValueError(f"unsupported cnn_feature_mode: {feature_mode}")


def _infer_base_channels_from_state_dict(state_dict: dict[str, Any]) -> int:
    key = "net.0.weight"
    if key not in state_dict:
        raise KeyError(f"checkpoint state_dict missing key: {key}")
    return int(state_dict[key].shape[0])


def _load_compare_model(
    checkpoint_path: Path,
    *,
    feature_mode: str,
    device: str,
) -> tuple[torch.nn.Module, torch.device]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"cnn checkpoint not found: {checkpoint_path}")
    dev = resolve_device(device)
    payload = torch.load(checkpoint_path, map_location=dev)
    if "model_state_dict" not in payload:
        raise KeyError("checkpoint missing field: model_state_dict")
    state_dict = payload["model_state_dict"]
    base_channels = _infer_base_channels_from_state_dict(state_dict)
    model = build_cnn_v1(
        in_channels=infer_input_channels(feature_mode),
        base_channels=base_channels,
    ).to(dev)
    model.load_state_dict(state_dict)
    model.eval()
    return model, dev


def _predict_mask(
    model: torch.nn.Module,
    device: torch.device,
    *,
    hard_before: NDArray[np.uint8],
    hard_after: NDArray[np.uint8],
    feature_mode: str,
    threshold: float,
) -> NDArray[np.uint8]:
    x = _build_feature(hard_before, hard_after, feature_mode)
    x_t = torch.from_numpy(x).unsqueeze(0).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x_t)
        probs = torch.sigmoid(logits)
        pred = (probs >= threshold).to(torch.uint8)
    return pred[0, 0].detach().cpu().numpy().astype(np.uint8)


def run_compare_sweep(
    *,
    eval_config: CompareEvalConfig,
    ofec_config: OFECConfig,
    component_code: ComponentCode | None = None,
) -> CompareEvalRunResult:
    if eval_config.frames_per_snr <= 0:
        raise ValueError("frames_per_snr must be > 0")
    if len(eval_config.snr_db_list) == 0:
        raise ValueError("snr_db_list must not be empty")

    model = None
    dev = resolve_device(eval_config.device)
    checkpoint_path = Path(eval_config.cnn_checkpoint_path)
    if eval_config.enable_cnn_postprocess:
        model, dev = _load_compare_model(
            checkpoint_path,
            feature_mode=eval_config.cnn_feature_mode,
            device=eval_config.device,
        )

    comp = component_code if component_code is not None else PlaceholderEBCH256239Adapter()
    build_meta = get_component_code_build_meta(comp)
    backend_requested = str(build_meta.get("requested_backend", "direct"))
    backend_active = str(build_meta.get("active_backend", type(comp).__name__))
    encoder = OFECEncoder(config=ofec_config, component_code=comp)
    runner = IBDDRunner(component_code=comp, mapping_B=ofec_config.B, mapping_N=ofec_config.N)

    timestamp = datetime.now(timezone.utc).isoformat()
    points: list[ComparePointResult] = []

    for snr_idx, snr_db in enumerate(eval_config.snr_db_list):
        total_bits = 0
        pre_errors = 0
        post_errors_ibdd = 0
        post_errors_ibdd_cnn = 0
        frame_errors_ibdd = 0
        frame_errors_ibdd_cnn = 0

        for frame_idx in range(eval_config.frames_per_snr):
            frame_rng = np.random.default_rng(_frame_seed(eval_config.seed, snr_idx, frame_idx))
            info = frame_rng.integers(0, 2, size=(ofec_config.B, ofec_config.N), dtype=np.uint8)
            encoded = encoder.encode(info)

            tx_bits = encoded.info_bits_matrix.reshape(-1)
            tx_symbols = _bits_to_16qam_symbols(tx_bits)
            rx_symbols = _add_awgn(tx_symbols, snr_db=snr_db, rng=frame_rng)
            rx_bits = _hard_demod_16qam(rx_symbols).reshape(ofec_config.B, ofec_config.N)

            pre_bit_errors = int(np.sum(rx_bits != info))
            pre_errors += pre_bit_errors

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
            ibdd_bits = ibdd_result.hard_bits_after
            post_err_ibdd = int(np.sum(ibdd_bits != info))
            post_errors_ibdd += post_err_ibdd
            frame_errors_ibdd += int(post_err_ibdd > 0)

            if eval_config.enable_cnn_postprocess:
                assert model is not None
                pred_mask = _predict_mask(
                    model=model,
                    device=dev,
                    hard_before=ibdd_result.hard_bits_before,
                    hard_after=ibdd_result.hard_bits_after,
                    feature_mode=eval_config.cnn_feature_mode,
                    threshold=eval_config.cnn_threshold,
                )
                ibdd_cnn_bits = np.bitwise_xor(ibdd_bits, pred_mask).astype(np.uint8)
            else:
                ibdd_cnn_bits = ibdd_bits.copy()
            post_err_ibdd_cnn = int(np.sum(ibdd_cnn_bits != info))
            post_errors_ibdd_cnn += post_err_ibdd_cnn
            frame_errors_ibdd_cnn += int(post_err_ibdd_cnn > 0)
            total_bits += int(info.size)

        post_ber_ibdd = compute_ber(post_errors_ibdd, total_bits)
        post_ber_ibdd_cnn = compute_ber(post_errors_ibdd_cnn, total_bits)
        points.append(
            ComparePointResult(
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
                cnn_enabled=bool(eval_config.enable_cnn_postprocess),
                total_bits=total_bits,
                pre_errors=pre_errors,
                post_errors_ibdd=post_errors_ibdd,
                post_errors_ibdd_cnn=post_errors_ibdd_cnn,
                pre_fec_ber=compute_ber(pre_errors, total_bits),
                post_fec_ber_ibdd=post_ber_ibdd,
                post_fec_ber_ibdd_cnn=post_ber_ibdd_cnn,
                gain_abs=float(post_ber_ibdd - post_ber_ibdd_cnn),
                frame_count=eval_config.frames_per_snr,
                frame_errors_ibdd=frame_errors_ibdd,
                frame_errors_ibdd_cnn=frame_errors_ibdd_cnn,
                frame_error_rate_ibdd=float(frame_errors_ibdd / eval_config.frames_per_snr),
                frame_error_rate_ibdd_cnn=float(frame_errors_ibdd_cnn / eval_config.frames_per_snr),
            )
        )

    summary = {
        "task": eval_config.task,
        "decoder_type": eval_config.decoder_type,
        "iter_num": eval_config.iter_num,
        "seed": eval_config.seed,
        "timestamp": timestamp,
        "point_count": len(points),
        "cnn_enabled": bool(eval_config.enable_cnn_postprocess),
        "cnn_checkpoint_path": str(checkpoint_path),
        "cnn_feature_mode": eval_config.cnn_feature_mode,
        "cnn_threshold": float(eval_config.cnn_threshold),
    }
    return CompareEvalRunResult(config=eval_config, points=points, summary=summary)


def export_compare_results(
    run_result: CompareEvalRunResult,
    *,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Path]:
    out_dir = (
        Path(run_result.config.artifacts_dir)
        if artifacts_dir is None
        else Path(artifacts_dir)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "compare_points.csv"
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
        "cnn_enabled",
        "total_bits",
        "pre_errors",
        "post_errors_ibdd",
        "post_errors_ibdd_cnn",
        "pre_fec_ber",
        "post_fec_ber_ibdd",
        "post_fec_ber_ibdd_cnn",
        "gain_abs",
        "frame_count",
        "frame_errors_ibdd",
        "frame_errors_ibdd_cnn",
        "frame_error_rate_ibdd",
        "frame_error_rate_ibdd_cnn",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary_payload = dict(run_result.summary)
    summary_payload["points"] = rows
    summary_path = out_dir / "compare_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "compare_points_csv": csv_path,
        "compare_summary_json": summary_path,
    }


# TODO(research-simplification): current CNN post-processing flips bits where
# `pred_mask==1`; this is a minimal research heuristic and not an optimized policy.
# TODO(standard-gap): standards-aligned iBDD+soft-aided integration (including SPR
# semantics and confidence gating) is not implemented in this compare baseline.
