from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ofec_research.ibdd import IBDDResult
from ofec_research.ofec import OFECEncodedBlock


@dataclass(frozen=True)
class MiningConfig:
    task: str = "residual_stall_mining"
    seed: int = 42
    enabled: bool = True
    save_dir: str = "artifacts/mining"
    max_samples: int = 1
    label_policy: str = "bit_level_v1"
    export_format: str = "npz"


@dataclass(frozen=True)
class MiningSample:
    sample_id: str
    truth_bits: NDArray[np.uint8]
    hard_bits_before: NDArray[np.uint8]
    hard_bits_after: NDArray[np.uint8]
    corrected_mask: NDArray[np.uint8]
    unresolved_mask: NDArray[np.uint8]
    normal_mask: NDArray[np.uint8]
    iter_trace: list[dict[str, Any]]
    meta: dict[str, Any]


def _make_sample_id(
    truth_bits: NDArray[np.uint8],
    hard_before: NDArray[np.uint8],
    hard_after: NDArray[np.uint8],
    seed: int,
    iter_num: int,
) -> str:
    h = hashlib.sha1()
    h.update(np.asarray(truth_bits, dtype=np.uint8).tobytes())
    h.update(np.asarray(hard_before, dtype=np.uint8).tobytes())
    h.update(np.asarray(hard_after, dtype=np.uint8).tobytes())
    h.update(str(seed).encode("ascii"))
    h.update(str(iter_num).encode("ascii"))
    return h.hexdigest()[:16]


def build_mining_sample(
    encoded_block: OFECEncodedBlock,
    ibdd_result: IBDDResult,
    config: MiningConfig,
    decoder_type: str,
    snr_db: float,
    esn0_db: float,
    sample_id: str | None = None,
) -> MiningSample:
    truth = np.asarray(encoded_block.info_bits_matrix, dtype=np.uint8)
    hard_before = np.asarray(ibdd_result.hard_bits_before, dtype=np.uint8)
    hard_after = np.asarray(ibdd_result.hard_bits_after, dtype=np.uint8)

    if truth.shape != hard_before.shape or truth.shape != hard_after.shape:
        raise ValueError("truth/hard bits shape mismatch when building mining sample")

    corrected = ((hard_before != truth) & (hard_after == truth)).astype(np.uint8)

    # unresolved includes true residual errors and decode-failure placeholders.
    unresolved_raw = ((hard_after != truth) | (ibdd_result.failure_map == 1)).astype(np.uint8)
    unresolved = np.where(corrected == 1, 0, unresolved_raw).astype(np.uint8)

    normal = np.where((corrected == 0) & (unresolved == 0), 1, 0).astype(np.uint8)

    if sample_id is None:
        sample_id = _make_sample_id(
            truth_bits=truth,
            hard_before=hard_before,
            hard_after=hard_after,
            seed=config.seed,
            iter_num=int(ibdd_result.meta.get("iter_num", 0)),
        )

    timestamp = datetime.now(timezone.utc).isoformat()
    iter_trace = []
    for item in ibdd_result.per_iter_status_stats:
        entry = dict(item)
        iter_trace.append(entry)

    # TODO(research-simplification): unresolved labels include coarse failure_map
    # placeholders inherited from current iBDD implementation.
    # TODO(standard-gap): unresolved/corrected semantics should be aligned with
    # standards-faithful OFEC front/back failure flags and SPR trigger rules.
    meta = {
        "task": config.task,
        "decoder_type": decoder_type,
        "iter_num": int(ibdd_result.meta.get("iter_num", 0)),
        "snr_db": float(snr_db),
        "esn0_db": float(esn0_db),
        "seed": int(config.seed),
        "sample_id": sample_id,
        "timestamp": timestamp,
        "label_policy": config.label_policy,
        "export_format": config.export_format,
        "executed_iters": int(ibdd_result.executed_iters),
        "stopped_early": bool(ibdd_result.stopped_early),
        "stop_reason": ibdd_result.stop_reason,
    }

    return MiningSample(
        sample_id=sample_id,
        truth_bits=truth,
        hard_bits_before=hard_before,
        hard_bits_after=hard_after,
        corrected_mask=corrected,
        unresolved_mask=unresolved,
        normal_mask=normal,
        iter_trace=iter_trace,
        meta=meta,
    )


def export_mining_sample(sample: MiningSample, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sample_{sample.sample_id}.npz"
    np.savez_compressed(
        out_path,
        truth_bits=sample.truth_bits,
        hard_bits_before=sample.hard_bits_before,
        hard_bits_after=sample.hard_bits_after,
        corrected_mask=sample.corrected_mask,
        unresolved_mask=sample.unresolved_mask,
        normal_mask=sample.normal_mask,
        iter_trace_json=np.array(json.dumps(sample.iter_trace, ensure_ascii=False)),
        meta_json=np.array(json.dumps(sample.meta, ensure_ascii=False)),
    )
    return out_path
