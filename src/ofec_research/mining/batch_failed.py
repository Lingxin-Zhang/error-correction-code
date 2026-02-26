from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import csv
import json
from pathlib import Path

import numpy as np

from ofec_research.component_code import ComponentCode, PlaceholderEBCH256239Adapter
from ofec_research.config import snr_db_to_esn0_db
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import OFECConfig, OFECEncoder

from .pipeline import MiningConfig, build_mining_sample, export_mining_sample
from ofec_research.eval.no_spr import (
    _add_awgn,
    _bits_to_16qam_symbols,
    _frame_seed,
    _hard_demod_16qam,
)


@dataclass(frozen=True)
class FailedMiningBatchConfig:
    task: str
    snr_db_list: list[float]
    target_failed_per_snr: int
    max_frames_per_snr: int
    min_post_error_bits: int
    seed: int
    output_dir: str
    bits_per_symbol: int = 4
    code_rate: float = 0.8
    dtype: str = "uint8"
    device: str = "cpu"


@dataclass(frozen=True)
class FailedMiningBatchResult:
    task: str
    timestamp: str
    output_dir: str
    total_exported: int
    exported_npz_paths: list[str]
    index_csv_path: str
    summary_json_path: str


def _validate_config(cfg: FailedMiningBatchConfig) -> None:
    if len(cfg.snr_db_list) == 0:
        raise ValueError("snr_db_list must not be empty")
    if cfg.target_failed_per_snr <= 0:
        raise ValueError("target_failed_per_snr must be > 0")
    if cfg.max_frames_per_snr <= 0:
        raise ValueError("max_frames_per_snr must be > 0")
    if cfg.min_post_error_bits <= 0:
        raise ValueError("min_post_error_bits must be > 0")


def run_failed_sample_mining_batch(
    *,
    config: FailedMiningBatchConfig,
    ofec_config: OFECConfig,
    ibdd_config: IBDDConfig,
    component_code: ComponentCode | None = None,
) -> FailedMiningBatchResult:
    _validate_config(config)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comp = component_code if component_code is not None else PlaceholderEBCH256239Adapter()
    encoder = OFECEncoder(config=ofec_config, component_code=comp)
    runner = IBDDRunner(component_code=comp, mapping_B=ofec_config.B, mapping_N=ofec_config.N)

    mining_cfg = MiningConfig(
        task=config.task,
        seed=config.seed,
        enabled=True,
        save_dir=str(out_dir),
        max_samples=config.target_failed_per_snr * len(config.snr_db_list),
        label_policy="bit_level_v1",
        export_format="npz",
    )

    rows: list[dict[str, object]] = []
    exported: list[str] = []
    timestamp = datetime.now(timezone.utc).isoformat()

    for snr_idx, snr_db in enumerate(config.snr_db_list):
        collected = 0
        esn0 = float(
            snr_db_to_esn0_db(
                snr_db=float(snr_db),
                bits_per_symbol=config.bits_per_symbol,
                code_rate=config.code_rate,
            )
        )
        for frame_idx in range(config.max_frames_per_snr):
            frame_rng = np.random.default_rng(_frame_seed(config.seed, snr_idx, frame_idx))
            info = frame_rng.integers(
                0, 2, size=(ofec_config.B, ofec_config.N), dtype=np.uint8
            )
            encoded = encoder.encode(info)
            tx_bits = encoded.info_bits_matrix.reshape(-1)
            tx_symbols = _bits_to_16qam_symbols(tx_bits)
            rx_symbols = _add_awgn(tx_symbols, snr_db=float(snr_db), rng=frame_rng)
            rx_bits = _hard_demod_16qam(rx_symbols).reshape(ofec_config.B, ofec_config.N)

            ibdd_result = runner.run(
                encoded_block=encoded,
                config=ibdd_config,
                initial_hard_bits=rx_bits,
            )
            pre_error_bits = int(np.sum(rx_bits != encoded.info_bits_matrix))
            post_error_bits = int(np.sum(ibdd_result.hard_bits_after != encoded.info_bits_matrix))
            if post_error_bits < config.min_post_error_bits:
                continue

            sample = build_mining_sample(
                encoded_block=encoded,
                ibdd_result=ibdd_result,
                config=mining_cfg,
                decoder_type=ibdd_config.decoder_type,
                snr_db=float(snr_db),
                esn0_db=esn0,
                sample_id=f"snr{snr_db:.2f}_f{frame_idx:05d}_{_frame_seed(config.seed, snr_idx, frame_idx)}",
            )
            sample = replace(
                sample,
                meta={
                    **sample.meta,
                    "frame_idx": int(frame_idx),
                    "pre_error_bits": int(pre_error_bits),
                    "post_error_bits": int(post_error_bits),
                    "snr_index": int(snr_idx),
                },
            )
            out = export_mining_sample(sample, out_dir=out_dir)
            exported.append(str(out))
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "snr_db": float(snr_db),
                    "esn0_db": esn0,
                    "frame_idx": int(frame_idx),
                    "pre_error_bits": int(pre_error_bits),
                    "post_error_bits": int(post_error_bits),
                    "executed_iters": int(ibdd_result.executed_iters),
                    "stopped_early": bool(ibdd_result.stopped_early),
                    "stop_reason": ibdd_result.stop_reason,
                    "npz_path": str(out),
                }
            )
            collected += 1
            if collected >= config.target_failed_per_snr:
                break

    index_path = out_dir / "failed_samples_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "snr_db",
            "esn0_db",
            "frame_idx",
            "pre_error_bits",
            "post_error_bits",
            "executed_iters",
            "stopped_early",
            "stop_reason",
            "npz_path",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    summary = {
        "task": config.task,
        "timestamp": timestamp,
        "seed": config.seed,
        "snr_db_list": [float(x) for x in config.snr_db_list],
        "target_failed_per_snr": int(config.target_failed_per_snr),
        "max_frames_per_snr": int(config.max_frames_per_snr),
        "min_post_error_bits": int(config.min_post_error_bits),
        "total_exported": len(exported),
        "index_csv_path": str(index_path),
    }
    summary_path = out_dir / "failed_samples_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return FailedMiningBatchResult(
        task=config.task,
        timestamp=timestamp,
        output_dir=str(out_dir),
        total_exported=len(exported),
        exported_npz_paths=exported,
        index_csv_path=str(index_path),
        summary_json_path=str(summary_path),
    )


# TODO(standard-gap): stall/failure definition currently relies on post-iBDD
# residual bit errors and does not implement full standards stall taxonomy.
# TODO(research-simplification): failed sample selection uses configurable error
# threshold and frame caps for data yield, not optimized sampling strategy.
