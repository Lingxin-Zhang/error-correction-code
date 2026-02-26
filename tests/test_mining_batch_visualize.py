from __future__ import annotations

from pathlib import Path

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.ibdd import IBDDConfig
from ofec_research.mining import FailedMiningBatchConfig, run_failed_sample_mining_batch
from ofec_research.ofec import OFECConfig
from ofec_research.visualization import visualize_mining_npz_directory


def test_visualize_mining_npz_directory_outputs_images(tmp_path: Path):
    mine_dir = tmp_path / "mine"
    vis_dir = tmp_path / "vis"
    mining_result = run_failed_sample_mining_batch(
        config=FailedMiningBatchConfig(
            task="failed_sample_mining",
            snr_db_list=[4.0],
            target_failed_per_snr=1,
            max_frames_per_snr=20,
            min_post_error_bits=1,
            seed=7,
            output_dir=str(mine_dir),
            bits_per_symbol=4,
            code_rate=0.8,
        ),
        ofec_config=OFECConfig(B=16, N=128, seed=7),
        ibdd_config=IBDDConfig(iter_num=5, seed=7, decoder_type="ibdd_hd_only"),
        component_code=PlaceholderEBCH256239Adapter(),
    )
    assert mining_result.total_exported >= 1

    vis_result = visualize_mining_npz_directory(
        input_dir=mine_dir,
        output_dir=vis_dir,
        scale=4,
        max_samples=10,
    )
    assert vis_result.total_samples >= 1
    assert Path(vis_result.index_csv_path).exists()
    assert Path(vis_result.summary_json_path).exists()
    first = vis_result.items[0]
    assert Path(first["truth_png"]).exists()
    assert Path(first["after_error_png"]).exists()
    assert Path(first["summary_json"]).exists()
