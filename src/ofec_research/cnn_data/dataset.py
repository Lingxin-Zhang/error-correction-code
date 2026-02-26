from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


REQUIRED_NPZ_FIELDS = {
    "hard_bits_before",
    "hard_bits_after",
    "corrected_mask",
    "unresolved_mask",
    "normal_mask",
    "iter_trace_json",
    "meta_json",
}


@dataclass(frozen=True)
class DataLoaders:
    train_loader: DataLoader
    val_loader: DataLoader


def build_sample_index(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"data_dir does not exist: {root}")
    paths = sorted(root.glob("sample_*.npz"))
    return [p.resolve() for p in paths]


def split_index(index: Iterable[Path], val_ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0,1), got {val_ratio}")
    items = [Path(x) for x in index]
    if len(items) == 0:
        return [], []
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(items))
    n_val = int(round(len(items) * val_ratio))
    n_val = min(max(n_val, 0), len(items))
    val_ids = set(int(i) for i in perm[:n_val])
    train = [items[i] for i in range(len(items)) if i not in val_ids]
    val = [items[i] for i in range(len(items)) if i in val_ids]
    return train, val


class MiningTorchDataset(Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]]):
    def __init__(
        self,
        sample_paths: Iterable[str | Path],
        feature_mode: str = "before_after",
        label_mode: str = "unresolved",
    ) -> None:
        self.sample_paths = [Path(p) for p in sample_paths]
        self.feature_mode = feature_mode
        self.label_mode = label_mode

    def __len__(self) -> int:
        return len(self.sample_paths)

    @staticmethod
    def _load_npz(path: Path) -> dict[str, Any]:
        npz = np.load(path, allow_pickle=True)
        missing = REQUIRED_NPZ_FIELDS.difference(npz.files)
        if missing:
            raise ValueError(
                f"sample {path} missing required field(s): {sorted(missing)}"
            )
        data: dict[str, Any] = {k: npz[k] for k in npz.files}
        return data

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        path = self.sample_paths[idx]
        payload = self._load_npz(path)

        before = np.asarray(payload["hard_bits_before"], dtype=np.float32)
        after = np.asarray(payload["hard_bits_after"], dtype=np.float32)
        xor = np.bitwise_xor(before.astype(np.uint8), after.astype(np.uint8)).astype(np.float32)

        if self.feature_mode == "before_after":
            x = np.stack([before, after], axis=0)
        elif self.feature_mode == "before_after_xor":
            x = np.stack([before, after, xor], axis=0)
        else:
            raise ValueError(f"unsupported feature_mode: {self.feature_mode}")

        if self.label_mode == "unresolved":
            y_np = np.asarray(payload["unresolved_mask"], dtype=np.float32)
        elif self.label_mode == "corrected":
            y_np = np.asarray(payload["corrected_mask"], dtype=np.float32)
        else:
            raise ValueError(f"unsupported label_mode: {self.label_mode}")

        if y_np.ndim != 2:
            raise ValueError(f"label mask must be 2-D, got shape={y_np.shape}")

        y = np.expand_dims(y_np, axis=0)

        meta_raw = str(payload["meta_json"])
        meta = json.loads(meta_raw)
        meta["path"] = str(path)

        return (
            torch.from_numpy(x).float(),
            torch.from_numpy(y).float(),
            meta,
        )


def _collate_with_meta(batch: list[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]]):
    xs = torch.stack([item[0] for item in batch], dim=0)
    ys = torch.stack([item[1] for item in batch], dim=0)
    metas = [item[2] for item in batch]
    return xs, ys, metas


def build_dataloaders(
    data_dir: str | Path,
    val_ratio: float,
    seed: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    feature_mode: str,
    label_mode: str,
    drop_last: bool = False,
) -> tuple[DataLoader, DataLoader]:
    index = build_sample_index(data_dir)
    train_idx, val_idx = split_index(index, val_ratio=val_ratio, seed=seed)

    if len(train_idx) == 0:
        raise ValueError("empty train split; adjust val_ratio or provide more samples")
    if len(val_idx) == 0:
        raise ValueError("empty val split; adjust val_ratio or provide more samples")

    train_ds = MiningTorchDataset(
        sample_paths=train_idx,
        feature_mode=feature_mode,
        label_mode=label_mode,
    )
    val_ds = MiningTorchDataset(
        sample_paths=val_idx,
        feature_mode=feature_mode,
        label_mode=label_mode,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        collate_fn=_collate_with_meta,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=_collate_with_meta,
    )
    return train_loader, val_loader
