from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ofec_research.cnn_data import MiningTorchDataset, build_sample_index
from ofec_research.config import CnnTrainConfigView

from .metrics import confusion_from_logits, precision_recall_f1
from .model import build_cnn_v1
from .train import infer_input_channels, resolve_device


def _collate_with_meta(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    metas = [b[2] for b in batch]
    return xs, ys, metas


def _infer_base_channels_from_state_dict(state_dict: dict[str, Any]) -> int:
    key = "net.0.weight"
    if key not in state_dict:
        raise KeyError(f"checkpoint state_dict missing key: {key}")
    return int(state_dict[key].shape[0])


def run_inference(
    *,
    data_dir: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    feature_mode: str,
    label_mode: str,
    batch_size: int,
    num_workers: int,
    threshold: float,
    device: str,
) -> dict[str, Any]:
    index = build_sample_index(data_dir)
    if len(index) == 0:
        raise ValueError(f"no samples found in {data_dir}")

    dataset = MiningTorchDataset(index, feature_mode=feature_mode, label_mode=label_mode)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_with_meta,
    )

    dev = resolve_device(device)

    ckpt_payload = torch.load(Path(checkpoint_path), map_location=dev)
    state_dict = ckpt_payload["model_state_dict"]
    base_channels = _infer_base_channels_from_state_dict(state_dict)

    model = build_cnn_v1(
        in_channels=infer_input_channels(feature_mode),
        base_channels=base_channels,
    ).to(dev)
    model.load_state_dict(state_dict)
    model.eval()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tp = fp = fn = 0
    saved_files: list[str] = []

    with torch.no_grad():
        for x, y, metas in loader:
            x = x.to(dev)
            y = y.to(dev)
            logits = model(x)
            probs = torch.sigmoid(logits)
            pred = (probs >= threshold).to(torch.uint8)

            c_tp, c_fp, c_fn = confusion_from_logits(logits=logits, target=y, threshold=threshold)
            tp += c_tp
            fp += c_fp
            fn += c_fn

            for i in range(pred.shape[0]):
                meta = dict(metas[i])
                sample_id = str(meta.get("sample_id", f"sample_{len(saved_files):06d}"))
                save_path = out_dir / f"pred_{sample_id}.npz"
                np.savez_compressed(
                    save_path,
                    pred_mask=pred[i, 0].detach().cpu().numpy().astype(np.uint8),
                    prob_map=probs[i, 0].detach().cpu().numpy().astype(np.float32),
                    meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
                )
                saved_files.append(str(save_path))

    prf = precision_recall_f1(tp=tp, fp=fp, fn=fn)
    summary = {
        "task": "cnn_v1_infer",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path),
        "threshold": float(threshold),
        "total_samples": len(index),
        "precision": prf["precision"],
        "recall": prf["recall"],
        "f1": prf["f1"],
        "saved_files": saved_files,
        "checkpoint_meta": {
            "epoch": int(ckpt_payload.get("epoch", 0)),
            "best_val_f1": float(ckpt_payload.get("best_val_f1", 0.0)),
        },
    }
    summary_path = out_dir / "infer_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "summary_path": summary_path,
        "summary": summary,
    }


def run_inference_from_config(train_cfg: CnnTrainConfigView) -> dict[str, Any]:
    ckpt = Path(train_cfg.save_dir) / "best.pt"
    out_dir = Path(train_cfg.save_dir) / "predictions"
    return run_inference(
        data_dir=train_cfg.data_dir,
        checkpoint_path=ckpt,
        output_dir=out_dir,
        feature_mode=train_cfg.feature_mode,
        label_mode=train_cfg.label_mode,
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        threshold=train_cfg.threshold,
        device=train_cfg.device,
    )
