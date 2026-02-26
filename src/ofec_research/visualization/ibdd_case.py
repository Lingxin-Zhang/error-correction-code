from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ofec_research.ibdd import IBDDResult
from ofec_research.ofec import OFECEncodedBlock


def _to_u8(arr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    out = np.asarray(arr, dtype=np.uint8)
    if out.ndim != 2:
        raise ValueError(f"expected 2-D matrix, got shape={out.shape}")
    return out


def _save_mask_png(
    mask: NDArray[np.uint8],
    *,
    out_path: Path,
    on_color: tuple[int, int, int],
    off_color: tuple[int, int, int] = (255, 255, 255),
    scale: int = 6,
) -> Path:
    m = _to_u8(mask)
    if np.any((m != 0) & (m != 1)):
        raise ValueError("mask must be binary (0/1)")
    rgb = np.zeros((m.shape[0], m.shape[1], 3), dtype=np.uint8)
    rgb[m == 0] = np.array(off_color, dtype=np.uint8)
    rgb[m == 1] = np.array(on_color, dtype=np.uint8)
    if scale > 1:
        rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    Image.fromarray(rgb, mode="RGB").save(out_path)
    return out_path


def generate_ibdd_visualization(
    *,
    encoded_block: OFECEncodedBlock,
    ibdd_result: IBDDResult,
    out_dir: str | Path,
    prefix: str = "ibdd_case",
    scale: int = 6,
) -> dict[str, str]:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    truth = _to_u8(encoded_block.info_bits_matrix)
    hard_before = _to_u8(ibdd_result.hard_bits_before)
    hard_after = _to_u8(ibdd_result.hard_bits_after)
    failure_map = _to_u8(ibdd_result.failure_map)

    if truth.shape != hard_before.shape or truth.shape != hard_after.shape:
        raise ValueError("truth/hard_before/hard_after shape mismatch")
    if failure_map.shape != truth.shape:
        raise ValueError("failure_map shape mismatch")

    before_error = (hard_before != truth).astype(np.uint8)
    after_error = (hard_after != truth).astype(np.uint8)
    corrected_mask = ((hard_before != truth) & (hard_after == truth)).astype(np.uint8)
    unresolved_mask = ((hard_after != truth) | (failure_map == 1)).astype(np.uint8)

    decoded_success = bool(np.sum(after_error) == 0)
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prefix": prefix,
        "shape": [int(truth.shape[0]), int(truth.shape[1])],
        "pre_error_bits": int(np.sum(before_error)),
        "post_error_bits": int(np.sum(after_error)),
        "corrected_bits": int(np.sum(corrected_mask)),
        "unresolved_bits": int(np.sum(unresolved_mask)),
        "failure_flag_bits": int(np.sum(failure_map)),
        "decoded_success": decoded_success,
        "executed_iters": int(ibdd_result.executed_iters),
        "stopped_early": bool(ibdd_result.stopped_early),
        "stop_reason": ibdd_result.stop_reason,
    }

    outputs: dict[str, Path] = {}
    outputs["truth_png"] = _save_mask_png(
        truth,
        out_path=out_root / f"{prefix}_truth.png",
        on_color=(0, 0, 0),
        off_color=(255, 255, 255),
        scale=scale,
    )
    outputs["hard_before_png"] = _save_mask_png(
        hard_before,
        out_path=out_root / f"{prefix}_hard_before.png",
        on_color=(0, 0, 0),
        off_color=(255, 255, 255),
        scale=scale,
    )
    outputs["hard_after_png"] = _save_mask_png(
        hard_after,
        out_path=out_root / f"{prefix}_hard_after.png",
        on_color=(0, 0, 0),
        off_color=(255, 255, 255),
        scale=scale,
    )
    outputs["before_error_png"] = _save_mask_png(
        before_error,
        out_path=out_root / f"{prefix}_before_error.png",
        on_color=(230, 57, 70),
        off_color=(255, 255, 255),
        scale=scale,
    )
    outputs["after_error_png"] = _save_mask_png(
        after_error,
        out_path=out_root / f"{prefix}_after_error.png",
        on_color=(214, 40, 40),
        off_color=(255, 255, 255),
        scale=scale,
    )
    outputs["corrected_png"] = _save_mask_png(
        corrected_mask,
        out_path=out_root / f"{prefix}_corrected.png",
        on_color=(46, 139, 87),
        off_color=(255, 255, 255),
        scale=scale,
    )
    outputs["unresolved_png"] = _save_mask_png(
        unresolved_mask,
        out_path=out_root / f"{prefix}_unresolved.png",
        on_color=(244, 162, 97),
        off_color=(255, 255, 255),
        scale=scale,
    )
    outputs["failure_map_png"] = _save_mask_png(
        failure_map,
        out_path=out_root / f"{prefix}_failure_map.png",
        on_color=(114, 9, 183),
        off_color=(255, 255, 255),
        scale=scale,
    )

    summary_path = out_root / f"{prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs["summary_json"] = summary_path
    return {k: str(v) for k, v in outputs.items()}

