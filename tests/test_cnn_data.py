from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ofec_research.cnn_data import (
    MiningTorchDataset,
    build_dataloaders,
    build_sample_index,
    split_index,
)
from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.mining import MiningConfig, build_mining_sample, export_mining_sample
from ofec_research.ofec import OFECConfig, OFECEncoder


def _make_npz_samples(out_dir: Path, count: int = 4, seed: int = 123) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for i in range(count):
        s = seed + i
        comp = PlaceholderEBCH256239Adapter()
        cfg = OFECConfig(B=16, N=128, seed=s)
        enc = OFECEncoder(config=cfg, component_code=comp)
        info = enc.generate_random_info_bits()
        encoded = enc.encode(info)

        initial = encoded.info_bits_matrix.copy()
        rng = np.random.default_rng(s)
        for _ in range(4):
            r = int(rng.integers(0, cfg.B))
            c = int(rng.integers(0, cfg.N))
            initial[r, c] ^= 1

        runner = IBDDRunner(component_code=comp, mapping_B=cfg.B, mapping_N=cfg.N)
        result = runner.run(
            encoded_block=encoded,
            config=IBDDConfig(iter_num=5, seed=s, decoder_type="ibdd_hd_only"),
            initial_hard_bits=initial,
        )
        sample = build_mining_sample(
            encoded_block=encoded,
            ibdd_result=result,
            config=MiningConfig(seed=s),
            decoder_type="ibdd_hd_only",
            snr_db=8.0,
            esn0_db=2.95,
        )
        created.append(export_mining_sample(sample, out_dir=out_dir))
    return created


def test_build_sample_index_and_split_reproducible(tmp_path: Path):
    data_dir = tmp_path / "mining"
    _make_npz_samples(data_dir, count=6, seed=10)
    index = build_sample_index(data_dir)
    assert len(index) == 6

    tr1, va1 = split_index(index, val_ratio=0.33, seed=77)
    tr2, va2 = split_index(index, val_ratio=0.33, seed=77)
    assert tr1 == tr2
    assert va1 == va2


def test_dataset_output_shape_and_type(tmp_path: Path):
    data_dir = tmp_path / "mining"
    _make_npz_samples(data_dir, count=2, seed=20)
    index = build_sample_index(data_dir)
    ds = MiningTorchDataset(index, feature_mode="before_after_xor", label_mode="unresolved")
    x, y, meta = ds[0]
    assert isinstance(x, torch.Tensor)
    assert isinstance(y, torch.Tensor)
    assert x.dtype == torch.float32
    assert y.dtype == torch.float32
    assert x.shape == (3, 16, 128)
    assert y.shape == (1, 16, 128)
    assert "sample_id" in meta


def test_dataloader_iterates_and_batch_shape(tmp_path: Path):
    data_dir = tmp_path / "mining"
    _make_npz_samples(data_dir, count=5, seed=30)
    train_loader, val_loader = build_dataloaders(
        data_dir=data_dir,
        val_ratio=0.4,
        seed=66,
        batch_size=2,
        num_workers=0,
        shuffle=True,
        feature_mode="before_after",
        label_mode="unresolved",
    )
    x, y, metas = next(iter(train_loader))
    assert x.ndim == 4 and y.ndim == 4
    assert x.shape[1:] == (2, 16, 128)
    assert y.shape[1:] == (1, 16, 128)
    assert isinstance(metas, list)
    assert len(metas) == x.shape[0]
    _ = next(iter(val_loader))


def test_invalid_sample_missing_field_raises_clear_error(tmp_path: Path):
    bad = tmp_path / "sample_bad.npz"
    np.savez_compressed(
        bad,
        hard_bits_before=np.zeros((16, 128), dtype=np.uint8),
        meta_json=np.array(json.dumps({"sample_id": "bad"})),
    )
    ds = MiningTorchDataset([bad], feature_mode="before_after", label_mode="unresolved")
    with pytest.raises(ValueError, match="missing required field"):
        _ = ds[0]


def test_contract_alignment_with_mining_npz(tmp_path: Path):
    data_dir = tmp_path / "mining"
    paths = _make_npz_samples(data_dir, count=1, seed=99)
    npz = np.load(paths[0], allow_pickle=True)
    required = {
        "hard_bits_before",
        "hard_bits_after",
        "corrected_mask",
        "unresolved_mask",
        "normal_mask",
        "iter_trace_json",
        "meta_json",
    }
    assert required.issubset(set(npz.files))
