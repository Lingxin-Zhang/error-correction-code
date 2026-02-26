from __future__ import annotations

from pathlib import Path

import numpy as np

from ofec_research.cnn_data import build_dataloaders, build_sample_index
from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.config import load_app_config
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.mining import MiningConfig, build_mining_sample, export_mining_sample
from ofec_research.ofec import OFECConfig, OFECEncoder


def _generate_one_sample(out_dir: Path, seed: int) -> None:
    comp = PlaceholderEBCH256239Adapter()
    cfg = OFECConfig(B=16, N=128, seed=seed)
    enc = OFECEncoder(config=cfg, component_code=comp)
    info = enc.generate_random_info_bits()
    encoded = enc.encode(info)

    initial = encoded.info_bits_matrix.copy()
    rng = np.random.default_rng(seed)
    for _ in range(4):
        r = int(rng.integers(0, cfg.B))
        c = int(rng.integers(0, cfg.N))
        initial[r, c] ^= 1

    runner = IBDDRunner(component_code=comp, mapping_B=cfg.B, mapping_N=cfg.N)
    result = runner.run(
        encoded_block=encoded,
        config=IBDDConfig(iter_num=5, seed=seed, decoder_type="ibdd_hd_only"),
        initial_hard_bits=initial,
    )

    sample = build_mining_sample(
        encoded_block=encoded,
        ibdd_result=result,
        config=MiningConfig(seed=seed),
        decoder_type="ibdd_hd_only",
        snr_db=8.0,
        esn0_db=2.95,
    )
    _ = export_mining_sample(sample, out_dir=out_dir)


def _ensure_min_samples(data_dir: Path, need: int, seed0: int) -> None:
    existing = build_sample_index(data_dir) if data_dir.exists() else []
    missing = max(0, need - len(existing))
    for i in range(missing):
        _generate_one_sample(data_dir, seed=seed0 + i)


def main() -> int:
    app = load_app_config(Path("configs/default.yaml"))
    c = app.cnn_data

    data_dir = Path(c.data_dir)
    _ensure_min_samples(data_dir=data_dir, need=4, seed0=c.seed)

    train_loader, val_loader = build_dataloaders(
        data_dir=c.data_dir,
        val_ratio=c.val_ratio,
        seed=c.seed,
        batch_size=c.batch_size,
        num_workers=c.num_workers,
        shuffle=c.shuffle,
        feature_mode=c.feature_mode,
        label_mode=c.label_mode,
        drop_last=c.drop_last,
    )

    x_train, y_train, meta_train = next(iter(train_loader))
    x_val, y_val, meta_val = next(iter(val_loader))

    print(f"train batch x shape: {tuple(x_train.shape)}")
    print(f"train batch y shape: {tuple(y_train.shape)}")
    print(f"train batch meta count: {len(meta_train)}")
    print(f"val batch x shape: {tuple(x_val.shape)}")
    print(f"val batch y shape: {tuple(y_val.shape)}")
    print(f"val batch meta count: {len(meta_val)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
