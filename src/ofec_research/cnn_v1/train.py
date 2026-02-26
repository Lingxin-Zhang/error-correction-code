from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn

from ofec_research.cnn_data import build_dataloaders
from ofec_research.config import CnnDataConfigView, CnnTrainConfigView

from .metrics import confusion_from_logits, precision_recall_f1
from .model import CNNV1, build_cnn_v1


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_input_channels(feature_mode: str) -> int:
    if feature_mode == "before_after":
        return 2
    if feature_mode == "before_after_xor":
        return 3
    raise ValueError(f"unsupported feature_mode: {feature_mode}")


def resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def train_one_step(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    x, y, _ = batch
    x = x.to(device)
    y = y.to(device)

    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu().item())


def save_checkpoint(
    model: CNNV1,
    out_path: Path,
    epoch: int,
    best_val_f1: float,
    train_config: dict[str, Any],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": int(epoch),
            "best_val_f1": float(best_val_f1),
            "train_config": train_config,
        },
        out_path,
    )
    return out_path


def load_checkpoint(model: CNNV1, checkpoint_path: Path, map_location: torch.device) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(payload["model_state_dict"])
    return payload


def _run_train_epoch(
    model: CNNV1,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    losses: list[float] = []
    for batch in loader:
        losses.append(train_one_step(model, batch, criterion, optimizer, device))
    return float(np.mean(losses)) if losses else 0.0


def _run_val_epoch(
    model: CNNV1,
    loader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
) -> tuple[float, dict[str, float]]:
    model.eval()
    losses: list[float] = []
    tp = fp = fn = 0

    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(float(loss.detach().cpu().item()))
            c_tp, c_fp, c_fn = confusion_from_logits(logits=logits, target=y, threshold=threshold)
            tp += c_tp
            fp += c_fp
            fn += c_fn

    metrics = precision_recall_f1(tp=tp, fp=fp, fn=fn)
    val_loss = float(np.mean(losses)) if losses else 0.0
    return val_loss, metrics


def run_training(
    *,
    cnn_data_cfg: CnnDataConfigView,
    train_cfg: CnnTrainConfigView,
) -> dict[str, Any]:
    set_global_seed(train_cfg.seed)
    device = resolve_device(train_cfg.device)

    train_loader, val_loader = build_dataloaders(
        data_dir=cnn_data_cfg.data_dir,
        val_ratio=cnn_data_cfg.val_ratio,
        seed=cnn_data_cfg.seed,
        batch_size=train_cfg.batch_size,
        num_workers=cnn_data_cfg.num_workers,
        shuffle=cnn_data_cfg.shuffle,
        feature_mode=train_cfg.feature_mode,
        label_mode=train_cfg.label_mode,
        drop_last=cnn_data_cfg.drop_last,
    )

    in_ch = infer_input_channels(train_cfg.feature_mode)
    model = build_cnn_v1(in_channels=in_ch, base_channels=train_cfg.base_channels).to(device)

    pos_weight_tensor = None
    if train_cfg.pos_weight is not None:
        pos_weight_tensor = torch.tensor([float(train_cfg.pos_weight)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    save_dir = Path(train_cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = 0
    best_path = save_dir / "best.pt"

    for epoch in range(1, train_cfg.epochs + 1):
        train_loss = _run_train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, m = _run_val_epoch(model, val_loader, criterion, device, train_cfg.threshold)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_precision": m["precision"],
            "val_recall": m["recall"],
            "val_f1": m["f1"],
        }
        history.append(record)

        if m["f1"] >= best_f1:
            best_f1 = m["f1"]
            best_epoch = epoch
            save_checkpoint(
                model=model,
                out_path=best_path,
                epoch=epoch,
                best_val_f1=best_f1,
                train_config={
                    "cnn_data": asdict(cnn_data_cfg),
                    "cnn_train": asdict(train_cfg),
                },
            )

    metrics_path = save_dir / "train_metrics.json"
    summary = {
        "task": "cnn_v1_train",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "best_epoch": best_epoch,
        "best_val_f1": float(best_f1),
        "history": history,
        "best_checkpoint": str(best_path),
    }
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "best_checkpoint": best_path,
        "metrics_path": metrics_path,
        "summary": summary,
    }


# TODO(research-simplification): CNN v1 currently uses only bit-plane features
# and no soft reliability channels from modem/decoder internals.
# TODO(standard-gap): unresolved-mask training targets are based on research
# placeholder failure semantics; standards-faithful SPR supervision is pending.
