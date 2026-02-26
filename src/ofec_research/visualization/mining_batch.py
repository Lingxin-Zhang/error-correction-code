from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .ibdd_case import _save_mask_png


@dataclass(frozen=True)
class MiningBatchVisualizationResult:
    total_samples: int
    index_csv_path: str
    summary_json_path: str
    items: list[dict[str, str]]


def _load_npz(path: Path) -> dict[str, Any]:
    npz = np.load(path, allow_pickle=True)
    data = {k: npz[k] for k in npz.files}
    if "truth_bits" not in data:
        raise ValueError(
            f"sample {path} missing required field 'truth_bits'; "
            "use failed mining batch script that exports truth bits"
        )
    return data


def _visualize_single_npz(path: Path, out_dir: Path, scale: int) -> dict[str, str]:
    payload = _load_npz(path)
    truth = np.asarray(payload["truth_bits"], dtype=np.uint8)
    before = np.asarray(payload["hard_bits_before"], dtype=np.uint8)
    after = np.asarray(payload["hard_bits_after"], dtype=np.uint8)
    corrected = np.asarray(payload["corrected_mask"], dtype=np.uint8)
    unresolved = np.asarray(payload["unresolved_mask"], dtype=np.uint8)

    if truth.shape != before.shape or truth.shape != after.shape:
        raise ValueError(f"truth/before/after shape mismatch in {path}")

    before_error = (before != truth).astype(np.uint8)
    after_error = (after != truth).astype(np.uint8)
    sample_id = path.stem.replace("sample_", "")

    sample_dir = out_dir / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    outputs["truth_png"] = str(
        _save_mask_png(
            truth,
            out_path=sample_dir / "truth.png",
            on_color=(0, 0, 0),
            off_color=(255, 255, 255),
            scale=scale,
        )
    )
    outputs["hard_before_png"] = str(
        _save_mask_png(
            before,
            out_path=sample_dir / "hard_before.png",
            on_color=(0, 0, 0),
            off_color=(255, 255, 255),
            scale=scale,
        )
    )
    outputs["hard_after_png"] = str(
        _save_mask_png(
            after,
            out_path=sample_dir / "hard_after.png",
            on_color=(0, 0, 0),
            off_color=(255, 255, 255),
            scale=scale,
        )
    )
    outputs["before_error_png"] = str(
        _save_mask_png(
            before_error,
            out_path=sample_dir / "before_error.png",
            on_color=(230, 57, 70),
            off_color=(255, 255, 255),
            scale=scale,
        )
    )
    outputs["after_error_png"] = str(
        _save_mask_png(
            after_error,
            out_path=sample_dir / "after_error.png",
            on_color=(214, 40, 40),
            off_color=(255, 255, 255),
            scale=scale,
        )
    )
    outputs["corrected_png"] = str(
        _save_mask_png(
            corrected,
            out_path=sample_dir / "corrected.png",
            on_color=(46, 139, 87),
            off_color=(255, 255, 255),
            scale=scale,
        )
    )
    outputs["unresolved_png"] = str(
        _save_mask_png(
            unresolved,
            out_path=sample_dir / "unresolved.png",
            on_color=(244, 162, 97),
            off_color=(255, 255, 255),
            scale=scale,
        )
    )

    summary = {
        "sample_id": sample_id,
        "source_npz": str(path),
        "shape": [int(truth.shape[0]), int(truth.shape[1])],
        "pre_error_bits": int(np.sum(before_error)),
        "post_error_bits": int(np.sum(after_error)),
        "corrected_bits": int(np.sum(corrected)),
        "unresolved_bits": int(np.sum(unresolved)),
        "decoded_success": bool(np.sum(after_error) == 0),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    summary_path = sample_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs["summary_json"] = str(summary_path)
    outputs["sample_id"] = sample_id
    return outputs


def visualize_mining_npz_directory(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    scale: int = 6,
    max_samples: int | None = None,
) -> MiningBatchVisualizationResult:
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    if not in_dir.exists():
        raise FileNotFoundError(f"input_dir does not exist: {in_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(in_dir.glob("sample_*.npz"))
    if max_samples is not None:
        paths = paths[: max(0, int(max_samples))]

    items: list[dict[str, str]] = []
    for p in paths:
        items.append(_visualize_single_npz(p, out_dir, scale=scale))

    index_csv = out_dir / "visualization_index.csv"
    with index_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "sample_id",
            "source_npz",
            "summary_json",
            "truth_png",
            "before_error_png",
            "after_error_png",
            "corrected_png",
            "unresolved_png",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for item in items:
            summary = json.loads(Path(item["summary_json"]).read_text(encoding="utf-8"))
            w.writerow(
                {
                    "sample_id": item["sample_id"],
                    "source_npz": summary["source_npz"],
                    "summary_json": item["summary_json"],
                    "truth_png": item["truth_png"],
                    "before_error_png": item["before_error_png"],
                    "after_error_png": item["after_error_png"],
                    "corrected_png": item["corrected_png"],
                    "unresolved_png": item["unresolved_png"],
                }
            )

    summary_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "total_samples": len(items),
        "index_csv_path": str(index_csv),
    }
    summary_json = out_dir / "visualization_summary.json"
    summary_json.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return MiningBatchVisualizationResult(
        total_samples=len(items),
        index_csv_path=str(index_csv),
        summary_json_path=str(summary_json),
        items=items,
    )


# TODO(research-simplification): batch visualization uses binary heatmaps and
# does not include publication-grade overlays/legends.
