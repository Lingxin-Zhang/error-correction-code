from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.ibdd import IBDDConfig
from ofec_research.mining import FailedMiningBatchConfig, run_failed_sample_mining_batch
from ofec_research.ofec import OFECConfig


def test_failed_sample_mining_batch_collects_failed_samples(tmp_path: Path):
    out_dir = tmp_path / "failed_samples"
    res = run_failed_sample_mining_batch(
        config=FailedMiningBatchConfig(
            task="failed_sample_mining",
            snr_db_list=[4.0],
            target_failed_per_snr=2,
            max_frames_per_snr=20,
            min_post_error_bits=1,
            seed=123,
            output_dir=str(out_dir),
            bits_per_symbol=4,
            code_rate=0.8,
        ),
        ofec_config=OFECConfig(B=16, N=128, seed=123),
        ibdd_config=IBDDConfig(iter_num=5, seed=123, decoder_type="ibdd_hd_only"),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    assert res.total_exported >= 1
    assert Path(res.summary_json_path).exists()
    assert Path(res.index_csv_path).exists()
    for p in res.exported_npz_paths:
        npz = np.load(p, allow_pickle=True)
        assert "truth_bits" in npz.files
        assert np.asarray(npz["truth_bits"], dtype=np.uint8).shape == (16, 128)
        meta = json.loads(str(npz["meta_json"]))
        assert meta["post_error_bits"] >= 1
        assert "frame_idx" in meta
        assert "snr_db" in meta
