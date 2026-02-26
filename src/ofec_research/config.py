from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import yaml


@dataclass(frozen=True)
class SimulationConfig:
    decoder_type: str
    iter_num: int
    snr_db: float
    esn0_db: float | None
    bits_per_symbol: int
    code_rate: float
    num_frames: int
    seed: int
    device: str


@dataclass(frozen=True)
class OFECConfigView:
    component_n: int | None
    component_k: int | None
    component_t: int | None
    B: int
    N: int
    standard_profile: str
    dtype: str
    device: str


@dataclass(frozen=True)
class IBDDConfigView:
    iter_num: int
    seed: int
    decoder_type: str
    early_stop_no_correction: bool
    dtype: str
    device: str


@dataclass(frozen=True)
class MiningConfigView:
    enabled: bool
    save_dir: str
    max_samples: int
    label_policy: str
    export_format: str
    task: str
    seed: int


@dataclass(frozen=True)
class CnnDataConfigView:
    data_dir: str
    batch_size: int
    num_workers: int
    val_ratio: float
    shuffle: bool
    seed: int
    feature_mode: str
    label_mode: str
    drop_last: bool


@dataclass(frozen=True)
class CnnTrainConfigView:
    epochs: int
    lr: float
    weight_decay: float
    batch_size: int
    threshold: float
    seed: int
    device: str
    save_dir: str
    feature_mode: str
    label_mode: str
    base_channels: int
    pos_weight: float | None
    data_dir: str
    num_workers: int


@dataclass(frozen=True)
class EvalNoSPRConfigView:
    task: str
    decoder_type: str
    iter_num: int
    snr_db_list: list[float]
    frames_per_snr: int
    min_frames_per_snr: int
    max_frames_per_snr: int
    stop_by_error_count: int | None
    seed: int
    bits_per_symbol: int
    code_rate: float
    device: str
    dtype: str
    artifacts_dir: str


@dataclass(frozen=True)
class EvalCompareConfigView:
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
    device: str
    dtype: str
    bits_per_symbol: int
    code_rate: float
    artifacts_dir: str


@dataclass(frozen=True)
class EvalComparePolicyConfigView:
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
    device: str
    dtype: str
    bits_per_symbol: int
    code_rate: float
    artifacts_dir: str


@dataclass(frozen=True)
class ReportConfigView:
    task: str
    no_spr_csv: str
    compare_csv: str
    compare_policy_csv: str
    output_dir: str
    ber_metric_mode: str
    target_snr_for_gain_plot: float | None


@dataclass(frozen=True)
class ManifestConfigView:
    enabled: bool
    output_dir: str
    project_name: str
    include_git_commit: bool
    include_config_snapshot: bool


@dataclass(frozen=True)
class ComponentCodeConfigView:
    backend: str
    strict_backend: bool
    device: str
    dtype: str


@dataclass(frozen=True)
class AlignmentConfigView:
    enabled: bool
    fail_on_error: bool
    output_path: str


@dataclass(frozen=True)
class AppConfig:
    simulation: SimulationConfig
    ofec: OFECConfigView
    ibdd: IBDDConfigView
    mining: MiningConfigView
    cnn_data: CnnDataConfigView
    cnn_train: CnnTrainConfigView
    eval_no_spr: EvalNoSPRConfigView
    eval_compare: EvalCompareConfigView
    eval_compare_policy: EvalComparePolicyConfigView
    report: ReportConfigView
    manifest: ManifestConfigView
    component_code: ComponentCodeConfigView
    alignment: AlignmentConfigView


def _as_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


def snr_db_to_esn0_db(snr_db: float, bits_per_symbol: int, code_rate: float) -> float:
    return snr_db - 10.0 * math.log10(bits_per_symbol * code_rate)


def load_config(path: Path) -> SimulationConfig:
    return load_app_config(path).simulation


def load_app_config(path: Path) -> AppConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    sim = raw["simulation"]
    esn0_db = sim.get("esn0_db")
    if esn0_db is None:
        esn0_db = snr_db_to_esn0_db(
            snr_db=float(sim["snr_db"]),
            bits_per_symbol=int(sim["bits_per_symbol"]),
            code_rate=float(sim["code_rate"]),
        )
    sim_cfg = SimulationConfig(
        decoder_type=str(sim["decoder_type"]),
        iter_num=int(sim["iter_num"]),
        snr_db=float(sim["snr_db"]),
        esn0_db=float(esn0_db),
        bits_per_symbol=int(sim["bits_per_symbol"]),
        code_rate=float(sim["code_rate"]),
        num_frames=int(sim["num_frames"]),
        seed=int(sim["seed"]),
        device=str(sim["device"]),
    )

    ofec = raw.get("ofec", {})
    ofec_cfg = OFECConfigView(
        component_n=int(ofec["component_n"]) if ofec.get("component_n") is not None else None,
        component_k=int(ofec["component_k"]) if ofec.get("component_k") is not None else None,
        component_t=int(ofec["component_t"]) if ofec.get("component_t") is not None else None,
        B=int(ofec.get("B", 16)),
        N=int(ofec.get("N", 128)),
        standard_profile=str(ofec.get("standard_profile", "oif_800zr")),
        dtype=str(ofec.get("dtype", "uint8")),
        device=str(ofec.get("device", sim_cfg.device)),
    )

    ibdd = raw.get("ibdd", {})
    ibdd_cfg = IBDDConfigView(
        iter_num=int(ibdd.get("iter_num", sim_cfg.iter_num)),
        seed=int(ibdd.get("seed", sim_cfg.seed)),
        decoder_type=str(ibdd.get("decoder_type", sim_cfg.decoder_type)),
        early_stop_no_correction=_as_bool(
            ibdd.get("early_stop_no_correction"), default=True
        ),
        dtype=str(ibdd.get("dtype", ofec_cfg.dtype)),
        device=str(ibdd.get("device", sim_cfg.device)),
    )

    mining = raw.get("mining", {})
    mining_cfg = MiningConfigView(
        enabled=_as_bool(mining.get("enabled"), default=False),
        save_dir=str(mining.get("save_dir", "artifacts/mining")),
        max_samples=int(mining.get("max_samples", 1)),
        label_policy=str(mining.get("label_policy", "bit_level_v1")),
        export_format=str(mining.get("export_format", "npz")),
        task=str(mining.get("task", "residual_stall_mining")),
        seed=int(mining.get("seed", sim_cfg.seed)),
    )

    cnn_data = raw.get("cnn_data", {})
    cnn_data_cfg = CnnDataConfigView(
        data_dir=str(cnn_data.get("data_dir", mining_cfg.save_dir)),
        batch_size=int(cnn_data.get("batch_size", 4)),
        num_workers=int(cnn_data.get("num_workers", 0)),
        val_ratio=float(cnn_data.get("val_ratio", 0.2)),
        shuffle=_as_bool(cnn_data.get("shuffle"), default=True),
        seed=int(cnn_data.get("seed", sim_cfg.seed)),
        feature_mode=str(cnn_data.get("feature_mode", "before_after")),
        label_mode=str(cnn_data.get("label_mode", "unresolved")),
        drop_last=_as_bool(cnn_data.get("drop_last"), default=False),
    )

    cnn_train = raw.get("cnn_train", {})
    pos_weight_raw = cnn_train.get("pos_weight")
    pos_weight = None if pos_weight_raw is None else float(pos_weight_raw)
    cnn_train_cfg = CnnTrainConfigView(
        epochs=int(cnn_train.get("epochs", 2)),
        lr=float(cnn_train.get("lr", 1e-3)),
        weight_decay=float(cnn_train.get("weight_decay", 0.0)),
        batch_size=int(cnn_train.get("batch_size", cnn_data_cfg.batch_size)),
        threshold=float(cnn_train.get("threshold", 0.5)),
        seed=int(cnn_train.get("seed", sim_cfg.seed)),
        device=str(cnn_train.get("device", sim_cfg.device)),
        save_dir=str(cnn_train.get("save_dir", "artifacts/cnn_v1")),
        feature_mode=str(cnn_train.get("feature_mode", cnn_data_cfg.feature_mode)),
        label_mode=str(cnn_train.get("label_mode", cnn_data_cfg.label_mode)),
        base_channels=int(cnn_train.get("base_channels", 16)),
        pos_weight=pos_weight,
        data_dir=str(cnn_train.get("data_dir", cnn_data_cfg.data_dir)),
        num_workers=int(cnn_train.get("num_workers", cnn_data_cfg.num_workers)),
    )

    eval_no_spr = raw.get("eval_no_spr", {})
    snr_db_list_raw = eval_no_spr.get("snr_db_list", [sim_cfg.snr_db])
    frames_per_snr = int(eval_no_spr.get("frames_per_snr", sim_cfg.num_frames))
    min_frames_per_snr = int(eval_no_spr.get("min_frames_per_snr", frames_per_snr))
    max_frames_per_snr = int(eval_no_spr.get("max_frames_per_snr", frames_per_snr))
    stop_by_error_count_raw = eval_no_spr.get("stop_by_error_count")
    stop_by_error_count = (
        None if stop_by_error_count_raw is None else int(stop_by_error_count_raw)
    )
    eval_no_spr_cfg = EvalNoSPRConfigView(
        task=str(eval_no_spr.get("task", "eval_no_spr_baseline")),
        decoder_type=str(eval_no_spr.get("decoder_type", ibdd_cfg.decoder_type)),
        iter_num=int(eval_no_spr.get("iter_num", ibdd_cfg.iter_num)),
        snr_db_list=[float(x) for x in snr_db_list_raw],
        frames_per_snr=frames_per_snr,
        min_frames_per_snr=min_frames_per_snr,
        max_frames_per_snr=max_frames_per_snr,
        stop_by_error_count=stop_by_error_count,
        seed=int(eval_no_spr.get("seed", sim_cfg.seed)),
        bits_per_symbol=int(eval_no_spr.get("bits_per_symbol", sim_cfg.bits_per_symbol)),
        code_rate=float(eval_no_spr.get("code_rate", sim_cfg.code_rate)),
        device=str(eval_no_spr.get("device", sim_cfg.device)),
        dtype=str(eval_no_spr.get("dtype", ibdd_cfg.dtype)),
        artifacts_dir=str(eval_no_spr.get("artifacts_dir", "artifacts/eval_no_spr")),
    )

    eval_compare = raw.get("eval_compare", {})
    compare_snr_raw = eval_compare.get("snr_db_list", eval_no_spr_cfg.snr_db_list)
    eval_compare_cfg = EvalCompareConfigView(
        task=str(eval_compare.get("task", "eval_compare_ibdd_vs_ibdd_cnn")),
        decoder_type=str(eval_compare.get("decoder_type", ibdd_cfg.decoder_type)),
        iter_num=int(eval_compare.get("iter_num", ibdd_cfg.iter_num)),
        snr_db_list=[float(x) for x in compare_snr_raw],
        frames_per_snr=int(eval_compare.get("frames_per_snr", eval_no_spr_cfg.frames_per_snr)),
        seed=int(eval_compare.get("seed", sim_cfg.seed)),
        enable_cnn_postprocess=_as_bool(
            eval_compare.get("enable_cnn_postprocess"), default=False
        ),
        cnn_checkpoint_path=str(
            eval_compare.get("cnn_checkpoint_path", f"{cnn_train_cfg.save_dir}/best.pt")
        ),
        cnn_threshold=float(eval_compare.get("cnn_threshold", cnn_train_cfg.threshold)),
        cnn_feature_mode=str(eval_compare.get("cnn_feature_mode", cnn_train_cfg.feature_mode)),
        device=str(eval_compare.get("device", sim_cfg.device)),
        dtype=str(eval_compare.get("dtype", ibdd_cfg.dtype)),
        bits_per_symbol=int(eval_compare.get("bits_per_symbol", sim_cfg.bits_per_symbol)),
        code_rate=float(eval_compare.get("code_rate", sim_cfg.code_rate)),
        artifacts_dir=str(eval_compare.get("artifacts_dir", "artifacts/eval_compare")),
    )

    eval_compare_policy = raw.get("eval_compare_policy", {})
    policy_snr_raw = eval_compare_policy.get("snr_db_list", eval_compare_cfg.snr_db_list)
    threshold_list_raw = eval_compare_policy.get(
        "cnn_threshold_list", [eval_compare_cfg.cnn_threshold]
    )
    stop_by_error_count_raw = eval_compare_policy.get("stop_by_error_count")
    stop_by_error_count = (
        None if stop_by_error_count_raw is None else int(stop_by_error_count_raw)
    )
    eval_compare_policy_cfg = EvalComparePolicyConfigView(
        task=str(eval_compare_policy.get("task", "eval_compare_policy")),
        decoder_type=str(eval_compare_policy.get("decoder_type", eval_compare_cfg.decoder_type)),
        iter_num=int(eval_compare_policy.get("iter_num", eval_compare_cfg.iter_num)),
        snr_db_list=[float(x) for x in policy_snr_raw],
        min_frames_per_snr=int(
            eval_compare_policy.get("min_frames_per_snr", eval_compare_cfg.frames_per_snr)
        ),
        max_frames_per_snr=int(
            eval_compare_policy.get("max_frames_per_snr", eval_compare_cfg.frames_per_snr)
        ),
        stop_by_error_count=stop_by_error_count,
        seed=int(eval_compare_policy.get("seed", eval_compare_cfg.seed)),
        cnn_checkpoint_path=str(
            eval_compare_policy.get("cnn_checkpoint_path", eval_compare_cfg.cnn_checkpoint_path)
        ),
        cnn_feature_mode=str(
            eval_compare_policy.get("cnn_feature_mode", eval_compare_cfg.cnn_feature_mode)
        ),
        postprocess_policy=str(eval_compare_policy.get("postprocess_policy", "flip_confident")),
        cnn_threshold_list=[float(x) for x in threshold_list_raw],
        device=str(eval_compare_policy.get("device", eval_compare_cfg.device)),
        dtype=str(eval_compare_policy.get("dtype", eval_compare_cfg.dtype)),
        bits_per_symbol=int(
            eval_compare_policy.get("bits_per_symbol", eval_compare_cfg.bits_per_symbol)
        ),
        code_rate=float(eval_compare_policy.get("code_rate", eval_compare_cfg.code_rate)),
        artifacts_dir=str(
            eval_compare_policy.get("artifacts_dir", "artifacts/eval_compare_policy")
        ),
    )

    report = raw.get("report", {})
    target_snr_raw = report.get("target_snr_for_gain_plot")
    target_snr = None if target_snr_raw is None else float(target_snr_raw)
    report_cfg = ReportConfigView(
        task=str(report.get("task", "report_aggregation")),
        no_spr_csv=str(report.get("no_spr_csv", f"{eval_no_spr_cfg.artifacts_dir}/curve_points.csv")),
        compare_csv=str(
            report.get("compare_csv", f"{eval_compare_cfg.artifacts_dir}/compare_points.csv")
        ),
        compare_policy_csv=str(
            report.get(
                "compare_policy_csv",
                f"{eval_compare_policy_cfg.artifacts_dir}/policy_points.csv",
            )
        ),
        output_dir=str(report.get("output_dir", "artifacts/report")),
        ber_metric_mode=str(report.get("ber_metric_mode", "post_fec_ber")),
        target_snr_for_gain_plot=target_snr,
    )

    manifest = raw.get("manifest", {})
    manifest_cfg = ManifestConfigView(
        enabled=_as_bool(manifest.get("enabled"), default=True),
        output_dir=str(manifest.get("output_dir", "artifacts/manifests")),
        project_name=str(manifest.get("project_name", "ofec-research")),
        include_git_commit=_as_bool(manifest.get("include_git_commit"), default=True),
        include_config_snapshot=_as_bool(
            manifest.get("include_config_snapshot"), default=True
        ),
    )

    component_code = raw.get("component_code", {})
    component_code_cfg = ComponentCodeConfigView(
        backend=str(component_code.get("backend", "placeholder")),
        strict_backend=_as_bool(component_code.get("strict_backend"), default=False),
        device=str(component_code.get("device", sim_cfg.device)),
        dtype=str(component_code.get("dtype", ofec_cfg.dtype)),
    )

    alignment = raw.get("alignment", {})
    alignment_cfg = AlignmentConfigView(
        enabled=_as_bool(alignment.get("enabled"), default=True),
        fail_on_error=_as_bool(alignment.get("fail_on_error"), default=False),
        output_path=str(
            alignment.get("output_path", "artifacts/alignment/alignment_report.json")
        ),
    )

    return AppConfig(
        simulation=sim_cfg,
        ofec=ofec_cfg,
        ibdd=ibdd_cfg,
        mining=mining_cfg,
        cnn_data=cnn_data_cfg,
        cnn_train=cnn_train_cfg,
        eval_no_spr=eval_no_spr_cfg,
        eval_compare=eval_compare_cfg,
        eval_compare_policy=eval_compare_policy_cfg,
        report=report_cfg,
        manifest=manifest_cfg,
        component_code=component_code_cfg,
        alignment=alignment_cfg,
    )
