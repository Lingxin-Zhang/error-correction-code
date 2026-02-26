from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ofec_research.cnn_v1 import (
    build_cnn_v1,
    confusion_from_logits,
    load_checkpoint,
    precision_recall_f1,
    run_inference,
    run_training,
    save_checkpoint,
    train_one_step,
)
from ofec_research.config import CnnDataConfigView, CnnTrainConfigView


def _write_dummy_sample(out_dir: Path, sample_id: str, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    before = rng.integers(0, 2, size=(16, 128), dtype=np.uint8)
    after = before.copy()
    unresolved = np.zeros((16, 128), dtype=np.uint8)
    corrected = np.zeros((16, 128), dtype=np.uint8)

    for _ in range(8):
        r = int(rng.integers(0, 16))
        c = int(rng.integers(0, 128))
        after[r, c] ^= 1
        unresolved[r, c] = 1

    normal = ((corrected == 0) & (unresolved == 0)).astype(np.uint8)
    meta = {
        "task": "residual_stall_mining",
        "decoder_type": "ibdd_hd_only",
        "iter_num": 5,
        "snr_db": 8.0,
        "esn0_db": 2.95,
        "seed": seed,
        "sample_id": sample_id,
        "timestamp": "2026-02-25T00:00:00+00:00",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"sample_{sample_id}.npz"
    np.savez_compressed(
        out,
        hard_bits_before=before,
        hard_bits_after=after,
        corrected_mask=corrected,
        unresolved_mask=unresolved,
        normal_mask=normal,
        iter_trace_json=np.array(json.dumps([])),
        meta_json=np.array(json.dumps(meta)),
    )
    return out


def test_model_forward_shape():
    model = build_cnn_v1(in_channels=3, base_channels=8)
    x = torch.randn(2, 3, 16, 128)
    y = model(x)
    assert y.shape == (2, 1, 16, 128)


def test_single_step_training_loss_is_finite():
    model = build_cnn_v1(in_channels=3, base_channels=8)
    criterion = torch.nn.BCEWithLogitsLoss()
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 16, 128)
    y = torch.randint(0, 2, (2, 1, 16, 128)).float()
    loss = train_one_step(model, (x, y, []), criterion, optim, torch.device("cpu"))
    assert isinstance(loss, float)
    assert np.isfinite(loss)


def test_metric_function_correctness():
    logits = torch.tensor([[[[10.0, -10.0], [10.0, -10.0]]]])
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    tp, fp, fn = confusion_from_logits(logits, target, threshold=0.5)
    m = precision_recall_f1(tp, fp, fn)
    assert (tp, fp, fn) == (1, 1, 1)
    assert abs(m["precision"] - 0.5) < 1e-8
    assert abs(m["recall"] - 0.5) < 1e-8
    assert abs(m["f1"] - 0.5) < 1e-8


def test_checkpoint_save_and_load(tmp_path: Path):
    model = build_cnn_v1(in_channels=3, base_channels=8)
    ckpt = tmp_path / "best.pt"
    save_checkpoint(model, ckpt, epoch=1, best_val_f1=0.1, train_config={"foo": "bar"})

    model2 = build_cnn_v1(in_channels=3, base_channels=8)
    payload = load_checkpoint(model2, ckpt, map_location=torch.device("cpu"))
    assert payload["epoch"] == 1
    assert abs(payload["best_val_f1"] - 0.1) < 1e-8

    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)


def test_inference_output_fields_complete(tmp_path: Path):
    data_dir = tmp_path / "samples"
    _write_dummy_sample(data_dir, "a", 1)
    _write_dummy_sample(data_dir, "b", 2)

    model = build_cnn_v1(in_channels=3, base_channels=8)
    ckpt = tmp_path / "best.pt"
    save_checkpoint(model, ckpt, epoch=1, best_val_f1=0.2, train_config={})

    out_dir = tmp_path / "preds"
    out = run_inference(
        data_dir=data_dir,
        checkpoint_path=ckpt,
        output_dir=out_dir,
        feature_mode="before_after_xor",
        label_mode="unresolved",
        batch_size=2,
        num_workers=0,
        threshold=0.5,
        device="cpu",
    )
    summary = out["summary"]
    for k in ["task", "total_samples", "precision", "recall", "f1", "saved_files"]:
        assert k in summary

    first = np.load(Path(summary["saved_files"][0]), allow_pickle=True)
    assert {"pred_mask", "prob_map", "meta_json"}.issubset(set(first.files))


def test_run_training_generates_checkpoint_and_metrics(tmp_path: Path):
    data_dir = tmp_path / "samples"
    for i in range(6):
        _write_dummy_sample(data_dir, f"s{i}", i)

    cnn_data_cfg = CnnDataConfigView(
        data_dir=str(data_dir),
        batch_size=2,
        num_workers=0,
        val_ratio=0.33,
        shuffle=True,
        seed=7,
        feature_mode="before_after_xor",
        label_mode="unresolved",
        drop_last=False,
    )
    train_cfg = CnnTrainConfigView(
        epochs=1,
        lr=1e-3,
        weight_decay=0.0,
        batch_size=2,
        threshold=0.5,
        seed=7,
        device="cpu",
        save_dir=str(tmp_path / "out"),
        feature_mode="before_after_xor",
        label_mode="unresolved",
        base_channels=8,
        pos_weight=None,
        data_dir=str(data_dir),
        num_workers=0,
    )
    out = run_training(cnn_data_cfg=cnn_data_cfg, train_cfg=train_cfg)
    assert Path(out["best_checkpoint"]).exists()
    assert Path(out["metrics_path"]).exists()
