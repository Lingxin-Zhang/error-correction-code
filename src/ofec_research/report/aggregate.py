from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class ReportConfig:
    task: str
    no_spr_csv: str
    compare_csv: str
    compare_policy_csv: str
    output_dir: str
    ber_metric_mode: str = "post_fec_ber"
    target_snr_for_gain_plot: float | None = None


NO_SPR_REQUIRED = {
    "task",
    "decoder_type",
    "iter_num",
    "snr_db",
    "esn0_db",
    "seed",
    "timestamp",
    "pre_fec_ber",
    "post_fec_ber",
}

COMPARE_REQUIRED = {
    "task",
    "decoder_type",
    "iter_num",
    "snr_db",
    "esn0_db",
    "seed",
    "timestamp",
    "pre_fec_ber",
    "post_fec_ber_ibdd",
    "post_fec_ber_ibdd_cnn",
    "gain_abs",
}

POLICY_REQUIRED = {
    "task",
    "decoder_type",
    "iter_num",
    "policy",
    "threshold",
    "snr_db",
    "esn0_db",
    "seed",
    "timestamp",
    "pre_fec_ber",
    "post_fec_ber_ibdd",
    "post_fec_ber_ibdd_cnn",
    "gain_abs",
    "stop_reason",
}


def _load_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"input csv not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = sorted(required.difference(fields))
        if missing:
            raise ValueError(f"{path} missing required field(s): {missing}")
        return [dict(r) for r in reader]


def _as_float(v: str, field: str, path: Path) -> float:
    try:
        return float(v)
    except Exception as e:  # pragma: no cover - defensive
        raise ValueError(f"failed to parse float field={field} in {path}: {v}") from e


def _metric_row(
    *,
    source: str,
    branch: str,
    snr_db: float,
    esn0_db: float,
    threshold: str,
    metric_name: str,
    metric_value: float,
    task: str,
    decoder_type: str,
    iter_num: str,
    seed: str,
    timestamp: str,
    source_path: Path,
) -> dict[str, str]:
    return {
        "source": source,
        "branch": branch,
        "snr_db": f"{snr_db:.10g}",
        "esn0_db": f"{esn0_db:.10g}",
        "threshold": threshold,
        "metric_name": metric_name,
        "metric_value": f"{metric_value:.10g}",
        "task": task,
        "decoder_type": decoder_type,
        "iter_num": str(iter_num),
        "seed": str(seed),
        "timestamp": timestamp,
        "source_path": str(source_path),
    }


def _build_summary_rows(
    *,
    no_spr_rows: list[dict[str, str]],
    compare_rows: list[dict[str, str]],
    policy_rows: list[dict[str, str]],
    no_spr_path: Path,
    compare_path: Path,
    policy_path: Path,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for r in no_spr_rows:
        snr = float(r["snr_db"])
        esn0 = float(r["esn0_db"])
        rows.append(
            _metric_row(
                source="no_spr",
                branch="shared",
                snr_db=snr,
                esn0_db=esn0,
                threshold="",
                metric_name="pre_fec_ber",
                metric_value=float(r["pre_fec_ber"]),
                task=r["task"],
                decoder_type=r["decoder_type"],
                iter_num=r["iter_num"],
                seed=r["seed"],
                timestamp=r["timestamp"],
                source_path=no_spr_path,
            )
        )
        rows.append(
            _metric_row(
                source="no_spr",
                branch="ibdd_baseline_no_spr",
                snr_db=snr,
                esn0_db=esn0,
                threshold="",
                metric_name="post_fec_ber",
                metric_value=float(r["post_fec_ber"]),
                task=r["task"],
                decoder_type=r["decoder_type"],
                iter_num=r["iter_num"],
                seed=r["seed"],
                timestamp=r["timestamp"],
                source_path=no_spr_path,
            )
        )

    for r in compare_rows:
        snr = float(r["snr_db"])
        esn0 = float(r["esn0_db"])
        rows.append(
            _metric_row(
                source="compare",
                branch="shared",
                snr_db=snr,
                esn0_db=esn0,
                threshold="",
                metric_name="pre_fec_ber",
                metric_value=float(r["pre_fec_ber"]),
                task=r["task"],
                decoder_type=r["decoder_type"],
                iter_num=r["iter_num"],
                seed=r["seed"],
                timestamp=r["timestamp"],
                source_path=compare_path,
            )
        )
        rows.append(
            _metric_row(
                source="compare",
                branch="ibdd_compare",
                snr_db=snr,
                esn0_db=esn0,
                threshold="",
                metric_name="post_fec_ber",
                metric_value=float(r["post_fec_ber_ibdd"]),
                task=r["task"],
                decoder_type=r["decoder_type"],
                iter_num=r["iter_num"],
                seed=r["seed"],
                timestamp=r["timestamp"],
                source_path=compare_path,
            )
        )
        rows.append(
            _metric_row(
                source="compare",
                branch="ibdd_cnn_compare",
                snr_db=snr,
                esn0_db=esn0,
                threshold="",
                metric_name="post_fec_ber",
                metric_value=float(r["post_fec_ber_ibdd_cnn"]),
                task=r["task"],
                decoder_type=r["decoder_type"],
                iter_num=r["iter_num"],
                seed=r["seed"],
                timestamp=r["timestamp"],
                source_path=compare_path,
            )
        )
        rows.append(
            _metric_row(
                source="compare",
                branch="delta_compare",
                snr_db=snr,
                esn0_db=esn0,
                threshold="",
                metric_name="gain_abs",
                metric_value=float(r["gain_abs"]),
                task=r["task"],
                decoder_type=r["decoder_type"],
                iter_num=r["iter_num"],
                seed=r["seed"],
                timestamp=r["timestamp"],
                source_path=compare_path,
            )
        )

    for r in policy_rows:
        snr = float(r["snr_db"])
        esn0 = float(r["esn0_db"])
        th = str(r["threshold"])
        rows.append(
            _metric_row(
                source="compare_policy",
                branch=f"policy_{r['policy']}",
                snr_db=snr,
                esn0_db=esn0,
                threshold=th,
                metric_name="post_fec_ber",
                metric_value=float(r["post_fec_ber_ibdd_cnn"]),
                task=r["task"],
                decoder_type=r["decoder_type"],
                iter_num=r["iter_num"],
                seed=r["seed"],
                timestamp=r["timestamp"],
                source_path=policy_path,
            )
        )
        rows.append(
            _metric_row(
                source="compare_policy",
                branch=f"delta_{r['policy']}",
                snr_db=snr,
                esn0_db=esn0,
                threshold=th,
                metric_name="gain_abs",
                metric_value=float(r["gain_abs"]),
                task=r["task"],
                decoder_type=r["decoder_type"],
                iter_num=r["iter_num"],
                seed=r["seed"],
                timestamp=r["timestamp"],
                source_path=policy_path,
            )
        )

    return sorted(
        rows,
        key=lambda x: (
            x["source"],
            x["branch"],
            float(x["snr_db"]),
            float(x["esn0_db"]),
            x["threshold"],
            x["metric_name"],
        ),
    )


def _draw_xy_plot(
    *,
    series: dict[str, list[tuple[float, float]]],
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    no_data_text: str,
) -> None:
    width, height = 900, 540
    left, top, right, bottom = 90, 60, 860, 460
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    draw.rectangle([left, top, right, bottom], outline="black", width=2)
    draw.text((width // 2 - 80, 20), title, fill="black")
    draw.text((width // 2 - 60, 500), x_label, fill="black")
    draw.text((15, 35), y_label, fill="black")

    if not series:
        draw.text((width // 2 - 70, height // 2), no_data_text, fill="gray")
        img.save(out_path, format="PNG")
        return

    colors = [
        "red",
        "blue",
        "green",
        "orange",
        "purple",
        "brown",
    ]
    points = [pt for arr in series.values() for pt in arr]
    x_min = min(x for x, _ in points)
    x_max = max(x for x, _ in points)
    y_min = min(y for _, y in points)
    y_max = max(y for _, y in points)
    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0

    def map_x(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * (right - left)

    def map_y(y: float) -> float:
        return bottom - (y - y_min) / (y_max - y_min) * (bottom - top)

    # ticks
    for i in range(5):
        tx = left + i * (right - left) / 4
        xv = x_min + i * (x_max - x_min) / 4
        draw.line([(tx, bottom), (tx, bottom + 6)], fill="black", width=1)
        draw.text((tx - 20, bottom + 10), f"{xv:.2f}", fill="black")
    for i in range(5):
        ty = bottom - i * (bottom - top) / 4
        yv = y_min + i * (y_max - y_min) / 4
        draw.line([(left - 6, ty), (left, ty)], fill="black", width=1)
        draw.text((5, ty - 8), f"{yv:.2e}", fill="black")

    # series and legend
    legend_x = right - 200
    legend_y = top + 10
    for idx, (label, arr) in enumerate(sorted(series.items(), key=lambda x: x[0])):
        color = colors[idx % len(colors)]
        arr_sorted = sorted(arr, key=lambda x: x[0])
        mapped = [(map_x(x), map_y(y)) for x, y in arr_sorted]
        if len(mapped) >= 2:
            draw.line(mapped, fill=color, width=2)
        for px, py in mapped:
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color, outline=color)

        ly = legend_y + idx * 18
        draw.line([(legend_x, ly + 6), (legend_x + 20, ly + 6)], fill=color, width=2)
        draw.text((legend_x + 26, ly), label, fill="black")

    img.save(out_path, format="PNG")


def _plot_ber_vs_snr(rows: list[dict[str, str]], out_path: Path) -> None:
    lines: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if r["metric_name"] != "post_fec_ber":
            continue
        key = None
        if r["source"] == "no_spr" and r["branch"] == "ibdd_baseline_no_spr":
            key = "iBDD (no_spr)"
        elif r["source"] == "compare" and r["branch"] == "ibdd_compare":
            key = "iBDD (compare)"
        elif r["source"] == "compare" and r["branch"] == "ibdd_cnn_compare":
            key = "iBDD+CNN (compare)"
        if key is None:
            continue
        lines.setdefault(key, []).append((float(r["snr_db"]), float(r["metric_value"])))

    _draw_xy_plot(
        series=lines,
        out_path=out_path,
        title="BER vs SNR",
        x_label="SNR (dB)",
        y_label="BER",
        no_data_text="No BER data",
    )


def _plot_ber_vs_esn0(rows: list[dict[str, str]], out_path: Path) -> None:
    lines: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if r["metric_name"] != "post_fec_ber":
            continue
        key = None
        if r["source"] == "no_spr" and r["branch"] == "ibdd_baseline_no_spr":
            key = "iBDD (no_spr)"
        elif r["source"] == "compare" and r["branch"] == "ibdd_compare":
            key = "iBDD (compare)"
        elif r["source"] == "compare" and r["branch"] == "ibdd_cnn_compare":
            key = "iBDD+CNN (compare)"
        if key is None:
            continue
        lines.setdefault(key, []).append((float(r["esn0_db"]), float(r["metric_value"])))

    _draw_xy_plot(
        series=lines,
        out_path=out_path,
        title="BER vs Es/N0",
        x_label="Es/N0 (dB)",
        y_label="BER",
        no_data_text="No BER data",
    )


def _plot_gain_vs_threshold(
    rows: list[dict[str, str]],
    out_path: Path,
    *,
    target_snr: float | None,
) -> None:
    pts: dict[float, list[tuple[float, float]]] = {}
    for r in rows:
        if r["source"] != "compare_policy" or r["metric_name"] != "gain_abs":
            continue
        snr = float(r["snr_db"])
        if target_snr is not None and abs(snr - target_snr) > 1e-9:
            continue
        th = float(r["threshold"]) if r["threshold"] else 0.0
        pts.setdefault(snr, []).append((th, float(r["metric_value"])))

    _draw_xy_plot(
        series={f"SNR={snr:g} dB": arr for snr, arr in pts.items()},
        out_path=out_path,
        title="Gain vs Threshold",
        x_label="Threshold",
        y_label="gain_abs",
        no_data_text="No gain data",
    )


def run_report_aggregation(config: ReportConfig) -> dict[str, Path]:
    no_spr_path = Path(config.no_spr_csv)
    compare_path = Path(config.compare_csv)
    policy_path = Path(config.compare_policy_csv)

    no_spr_rows = _load_csv(no_spr_path, NO_SPR_REQUIRED)
    compare_rows = _load_csv(compare_path, COMPARE_REQUIRED)
    policy_rows = _load_csv(policy_path, POLICY_REQUIRED)

    summary_rows = _build_summary_rows(
        no_spr_rows=no_spr_rows,
        compare_rows=compare_rows,
        policy_rows=policy_rows,
        no_spr_path=no_spr_path,
        compare_path=compare_path,
        policy_path=policy_path,
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / "summary_table.csv"
    fieldnames = [
        "source",
        "branch",
        "snr_db",
        "esn0_db",
        "threshold",
        "metric_name",
        "metric_value",
        "task",
        "decoder_type",
        "iter_num",
        "seed",
        "timestamp",
        "source_path",
    ]
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    snr_values = sorted(
        {
            _as_float(r["snr_db"], field="snr_db", path=Path(r["source_path"]))
            for r in summary_rows
        }
    )
    threshold_values = sorted(
        {
            _as_float(r["threshold"], field="threshold", path=Path(r["source_path"]))
            for r in summary_rows
            if r["threshold"] != ""
        }
    )
    summary = {
        "task": config.task,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rows_loaded_by_source": {
            "no_spr": len(no_spr_rows),
            "compare": len(compare_rows),
            "compare_policy": len(policy_rows),
        },
        "summary_rows_count": len(summary_rows),
        "snr_coverage": snr_values,
        "threshold_coverage": threshold_values,
        "source_paths": {
            "no_spr_csv": str(no_spr_path),
            "compare_csv": str(compare_path),
            "compare_policy_csv": str(policy_path),
        },
    }
    summary_json = out_dir / "report_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    ber_png = out_dir / "ber_vs_snr.png"
    ber_esn0_png = out_dir / "ber_vs_esn0.png"
    gain_png = out_dir / "gain_vs_threshold.png"
    _plot_ber_vs_snr(summary_rows, ber_png)
    _plot_ber_vs_esn0(summary_rows, ber_esn0_png)
    _plot_gain_vs_threshold(summary_rows, gain_png, target_snr=config.target_snr_for_gain_plot)

    return {
        "summary_table_csv": summary_csv,
        "report_summary_json": summary_json,
        "ber_vs_snr_png": ber_png,
        "ber_vs_esn0_png": ber_esn0_png,
        "gain_vs_threshold_png": gain_png,
    }


# TODO(research-simplification): report aggregation currently uses fixed metric
# projections and lightweight matplotlib figures without publication-grade styling.
# TODO(standard-gap): cross-standard statistical confidence intervals and
# standards-faithful report baselines are not yet integrated.
