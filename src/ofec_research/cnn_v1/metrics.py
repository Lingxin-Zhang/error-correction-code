from __future__ import annotations

import torch


def confusion_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
) -> tuple[int, int, int]:
    probs = torch.sigmoid(logits)
    pred = (probs >= threshold).to(torch.int64)
    tgt = (target >= 0.5).to(torch.int64)

    tp = int(((pred == 1) & (tgt == 1)).sum().item())
    fp = int(((pred == 1) & (tgt == 0)).sum().item())
    fn = int(((pred == 0) & (tgt == 1)).sum().item())
    return tp, fp, fn


def precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
