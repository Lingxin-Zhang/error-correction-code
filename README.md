# OFEC Research Baseline @Zlx

## Project Goal
- Build a research-grade OFEC baseline chain:
  `OFEC encode -> 16QAM -> AWGN -> hard decision -> HD-only iBDD`
- Keep iBDD iteration count configurable.
- Keep BDD component decode status in 3 states:
  `valid_codeword`, `corrected`, `decode_failure`.
- Prepare residual-error mining and CNN post-processing pipeline.

## Scope Boundary (Research Version)
- This project is a research implementation, not a full standards-conformance implementation yet.
- Priority in phase-1:
  - eBCH behavior correctness
  - OFEC topology correctness
  - HD-only iBDD behavior correctness
- Standards details that are not yet implemented must be marked as `TODO`.

## Terminology Baseline
- `OFEC (Open FEC)`: research version in this repo first.
- `Component code`: target `eBCH(256,239)` via adapter (library can be replaced later).
- `OFEC fixed params in phase-1`: `B=16`, `N=128`.
- `OFEC standard profile`: `oif_800zr` (mainline in this repo).
- `Double protection constraint`: each OFEC bit must be protected by two component codewords.
- `iBDD`: iterative bounded-distance decoding.
- `HD-only iBDD`: no SPR, no soft-aided assist in phase-1.
- `BDD status`:
  - `valid_codeword`: input already valid, no correction needed
  - `corrected`: correction succeeded within decoder capability
  - `decode_failure`: decoder failed to output valid correction

## Current Status
- Subtask A completed:
  - project scaffold
  - config loader
  - SNR to Es/N0 conversion utility
  - CLI dry-run entry
  - initial tests
- Subtask B completed:
  - documentation baseline for scope boundary, TODO policy, and terminology.
- Subtask D completed:
  - unified component-code interface (`encode`, `bdd_decode`)
  - mandatory `BDDStatus` enum with 3 states
  - runnable adapter `PlaceholderEBCH256239Adapter`
  - unit tests covering `valid_codeword` / `corrected` / `decode_failure`
- Subtask E completed:
  - OFEC data structures, stable mapping/indexing, encode-only pipeline
- Subtask F completed:
  - HD-only iBDD loop, per-iteration row/col status stats, early-stop
- Subtask G completed:
  - residual/stall mining scaffold with bit-level masks and NPZ export
- Subtask H completed:
  - CNN data input scaffold:
    - mining NPZ index builder
    - deterministic train/val split
    - PyTorch `MiningTorchDataset`
    - DataLoader builder with meta-safe collate
- Subtask I completed:
  - CNN v1 training/inference closure:
    - lightweight 2D CNN (`x: BxCx16x128` -> `logits: Bx1x16x128`)
    - train/val loop with BCEWithLogitsLoss and `precision/recall/f1`
    - best-checkpoint save/load and inference export
    - artifacts output under `artifacts/cnn_v1/`
- Subtask J completed:
  - No-SPR baseline evaluation scaffold:
    - `OFEC encode -> 16QAM -> AWGN -> hard decision -> HD-only iBDD`
    - SNR sweep (`snr_db_list`) with configurable frames per point
    - curve artifacts export (`curve_points.csv`, `run_summary.json`)
- Subtask K completed:
  - iBDD vs iBDD+CNN compare evaluation scaffold:
    - same-frame dual-branch accounting (`post_fec_ber_ibdd` vs `post_fec_ber_ibdd_cnn`)
    - CNN v1 checkpoint-based post-processing branch
    - compare artifacts export (`compare_points.csv`, `compare_summary.json`)
- Subtask L completed:
  - compare-policy and low-BER stabilization scaffold:
    - post-processing policy switch (`flip_all`, `flip_confident`)
    - threshold sweep (`cnn_threshold_list`)
    - stop strategy (`min/max_frames_per_snr`, optional `stop_by_error_count`)
    - policy artifacts export (`policy_points.csv`, `policy_summary.json`)
- Subtask M completed:
  - report aggregation and plotting scaffold:
    - unified aggregation across no-spr / compare / compare-policy CSVs
    - summary table + summary json for report tracing
    - minimal BER-vs-SNR and gain-vs-threshold plots
- Subtask N completed:
  - run-manifest and reproducibility scaffold:
    - unified run manifest schema and io helpers
    - manifest integration in no-spr / compare / compare-policy / report demos
    - report-to-upstream run linking by artifact path
- Subtask O completed:
  - standards-alignment entry scaffold:
    - pluggable component-code backend factory (`placeholder`, `real_ebch`)
    - strict/fallback backend selection policy with clear runtime metadata
    - alignment gates (`component params`, `OFEC mapping`, `iBDD status conservation`)
    - alignment report export (`artifacts/alignment/alignment_report.json`)
- Task A completed (OIF-800ZR mainline core chain):
  - upgraded `real_ebch` from delegate skeleton to internal eBCH-like `n=256,k=239` real path
  - OFEC mapping now tracks OIF-style symbolic coordinates `{R,C,r,c}` with consistency checks
  - No-SPR demo defaults to `component_code.backend=real_ebch`
  - end-to-end chain verified: `OFEC encode -> 16QAM -> AWGN -> hard decision -> HD-only iBDD`
- Task B completed (OIF no-CNN evaluation hardening):
  - no-spr stop-policy stabilized via `min/max_frames_per_snr` + optional `stop_by_error_count`
  - per-point `stop_reason` exported for low-BER run traceability
- Task C completed (iBDD optional CNN postprocess switch):
  - compare path now supports `enable_cnn_postprocess` toggle
  - `cnn_enabled=false`: no checkpoint required, `post_fec_ber_ibdd_cnn` mirrors iBDD baseline
  - `cnn_enabled=true`: checkpoint required and CNN postprocess branch enabled
- Task C+ hardening completed (vector-level and clause-level consistency gates):
  - added `real_ebch` fixed-vector regression suite (`run_research_oif_ebch_vector_suite`)
  - added OFEC clause-level mapping and flatten output-order consistency validation
  - alignment report now includes:
    - `ebch_vector_consistency_gate`
    - `ofec_clause_mapping_output_order_gate`

## Directory Layout
- `src/ofec_research/`: core code
- `tests/`: unit tests
- `configs/`: experiment configs
- `scripts/`: helper scripts
- `docs/`: design/spec notes
- `artifacts/`: generated outputs
- Chinese architecture guide (folder-by-folder, file-by-file):
  - `docs/PROJECT_ARCHITECTURE_CN.md`
- Mainline function-level reading map (from demo entry to `bdd_decode`):
  - `docs/MAINLINE_CODE_READING_MAP_CN.md`

## Run
1. Install deps (after activating a new conda env): `pip install -e .[dev]`
2. Check env: `python scripts/check_env.py`
3. Run tests: `python -m pytest -q`
4. Dry-run: `python -m ofec_research.cli --config configs/default.yaml --dry-run`
5. OFEC encode demo: `$env:PYTHONPATH='src'; python scripts/demo_ofec_encode.py`
6. iBDD demo: `$env:PYTHONPATH='src'; python scripts/demo_ibdd.py`
7. Mining demo: `$env:PYTHONPATH='src'; python scripts/demo_mining.py`
8. DataLoader demo: `$env:PYTHONPATH='src'; python scripts/demo_dataloader.py`
9. CNN v1 train demo: `$env:PYTHONPATH='src'; python scripts/train_cnn_v1.py`
10. CNN v1 infer demo: `$env:PYTHONPATH='src'; python scripts/infer_cnn_v1.py`
11. No-SPR eval demo: `$env:PYTHONPATH='src'; python scripts/demo_no_spr_eval.py`
12. Compare eval demo: `$env:PYTHONPATH='src'; python scripts/demo_compare_eval.py`
13. Compare policy eval demo: `$env:PYTHONPATH='src'; python scripts/demo_compare_policy_eval.py`
14. Report aggregation demo: `$env:PYTHONPATH='src'; python scripts/demo_report.py`
15. One-click freeze bundle demo: `$env:PYTHONPATH='src'; python scripts/demo_freeze_pipeline.py --config configs/freeze_oif_mainline.yaml --quick`
16. Chinese README: `README_CN.md`
16.1 Chinese architecture document: `docs/PROJECT_ARCHITECTURE_CN.md`
16.2 Mainline function-level map: `docs/MAINLINE_CODE_READING_MAP_CN.md`
17. iBDD success/failure visualization demo:
    - `$env:PYTHONPATH='src'; python scripts/demo_ibdd_visualize.py --output-dir artifacts/ibdd_visualization --seed 42 --flip-count 8`
18. Batch failed-sample mining (iBDD residuals only):
    - `$env:PYTHONPATH='src'; python scripts/demo_mining_failed_batch.py --output-dir artifacts/mining_failed_batch --snr-db-list 4.0,6.0 --target-failed-per-snr 10 --max-frames-per-snr 200 --seed 42`
19. Batch failed-sample visualization:
    - `$env:PYTHONPATH='src'; python scripts/demo_mining_visualize_batch.py --input-dir artifacts/mining_failed_batch --output-dir artifacts/mining_failed_batch_viz --max-samples 100`

## Metrics and Outputs (Planned Contract)
- Main x-axis: `snr_db`
- Also support `esn0_db` via config and conversion utility
- Minimum stats:
  - `pre_fec_ber`
  - `post_fec_ber`
- Saved result fields must include:
  - `decoder_type`
  - `iter_num`
  - `snr_db`
  - `esn0_db`

## Mining Sample Contract (NPZ v1)
Export file: `sample_<sample_id>.npz`
- Arrays:
  - `truth_bits` (uint8, shape `B x N`)
  - `hard_bits_before` (uint8, shape `B x N`)
  - `hard_bits_after` (uint8, shape `B x N`)
  - `corrected_mask` (uint8, 0/1, shape `B x N`)
  - `unresolved_mask` (uint8, 0/1, shape `B x N`)
  - `normal_mask` (uint8, 0/1, shape `B x N`)
- JSON strings:
  - `iter_trace_json` (per-iteration trace list)
  - `meta_json` (metadata dict)

## iBDD Visualization Contract (Research v1)
- Script:
  - `scripts/demo_ibdd_visualize.py`
- Purpose:
  - compare encoder-side truth bits (`info_bits_matrix`) with iBDD input/output hard bits
  - visualize decode success/failure and unresolved patterns
- Outputs (default prefix `ibdd_case`):
  - `<prefix>_truth.png`
  - `<prefix>_hard_before.png`
  - `<prefix>_hard_after.png`
  - `<prefix>_before_error.png`
  - `<prefix>_after_error.png`
  - `<prefix>_corrected.png`
  - `<prefix>_unresolved.png`
  - `<prefix>_failure_map.png`
  - `<prefix>_summary.json`
- `summary.json` minimum fields:
  - `pre_error_bits`
  - `post_error_bits`
  - `corrected_bits`
  - `unresolved_bits`
  - `decoded_success`
  - `executed_iters`, `stopped_early`, `stop_reason`

## Failed-Sample Batch Mining Contract (Research v1)
- Script:
  - `scripts/demo_mining_failed_batch.py`
- Purpose:
  - run `encode -> mod -> awgn -> demod -> iBDD`
  - export only frames with `post_error_bits >= min_post_error_bits`
- Main outputs:
  - `<output_dir>/sample_*.npz`
  - `<output_dir>/failed_samples_index.csv`
  - `<output_dir>/failed_samples_summary.json`
- Index CSV fields:
  - `sample_id`, `snr_db`, `esn0_db`, `frame_idx`
  - `pre_error_bits`, `post_error_bits`
  - `executed_iters`, `stopped_early`, `stop_reason`, `npz_path`

## Failed-Sample Batch Visualization Contract (Research v1)
- Script:
  - `scripts/demo_mining_visualize_batch.py`
- Input:
  - directory of `sample_*.npz` exported by failed-sample mining
- Main outputs:
  - `<output_dir>/<sample_id>/truth.png`
  - `<output_dir>/<sample_id>/before_error.png`
  - `<output_dir>/<sample_id>/after_error.png`
  - `<output_dir>/<sample_id>/corrected.png`
  - `<output_dir>/<sample_id>/unresolved.png`
  - `<output_dir>/<sample_id>/summary.json`
  - `<output_dir>/visualization_index.csv`
  - `<output_dir>/visualization_summary.json`

`meta_json` minimum fields:
- `task`
- `decoder_type`
- `iter_num`
- `snr_db`
- `esn0_db`
- `seed`
- `sample_id`
- `timestamp`

## CNN Data Contract (Research v1)
- Input feature modes:
  - `before_after`: channels `[hard_bits_before, hard_bits_after]`
  - `before_after_xor`: channels `[before, after, xor(before, after)]`
- Label modes:
  - `unresolved` -> `unresolved_mask`
  - `corrected` -> `corrected_mask`
- Dataset output:
  - `x`: float32 tensor, shape `C x B x N`
  - `y`: float32 tensor, shape `1 x B x N`
  - `meta`: dict (includes `sample_id`, source path)
- DataLoader output:
  - `x_batch`: `batch x C x B x N`
  - `y_batch`: `batch x 1 x B x N`
  - `meta_batch`: `list[dict]`

## CNN v1 Train/Infer Contract (Research v1)
- Training:
  - Script: `scripts/train_cnn_v1.py`
  - Config source: `cnn_train` + `cnn_data` in `configs/default.yaml`
  - Objective: predict `unresolved_mask` by default (`label_mode: unresolved`)
  - Outputs:
    - `artifacts/cnn_v1/best.pt`
    - `artifacts/cnn_v1/train_metrics.json`
- Inference:
  - Script: `scripts/infer_cnn_v1.py`
  - Input: mining NPZ directory (`cnn_train.data_dir`) + checkpoint
  - Per-sample output: `pred_<sample_id>.npz` with:
    - `pred_mask` (uint8)
    - `prob_map` (float32)
    - `meta_json`
  - Summary output: `artifacts/cnn_v1/predictions/infer_summary.json`

## No-SPR Evaluation Contract (Research v1)
- Script: `scripts/demo_no_spr_eval.py`
- Pipeline:
  - `OFEC encode -> 16QAM -> AWGN -> hard decision -> HD-only iBDD`
- Config source: `eval_no_spr` in `configs/default.yaml`
- Stop-policy fields:
  - `min_frames_per_snr`
  - `max_frames_per_snr`
  - `stop_by_error_count` (optional; checks post-FEC error accumulation)
- Main output files:
  - `artifacts/eval_no_spr/curve_points.csv`
  - `artifacts/eval_no_spr/run_summary.json`
- Per-point minimum fields:
  - `task`, `decoder_type`, `iter_num`, `snr_db`, `esn0_db`, `seed`, `timestamp`
  - `backend_requested`, `backend_active`
  - `total_bits`, `pre_errors`, `post_errors`, `pre_fec_ber`, `post_fec_ber`
  - `frame_count`, `frame_errors`, `frame_error_rate`, `stop_reason`

## Compare Evaluation Contract (Research v1)
- Script: `scripts/demo_compare_eval.py`
- Pipeline:
  - shared frame generation/channel path
  - branch-A: `HD-only iBDD`
  - branch-B: `HD-only iBDD + CNN post-processing` (optional, controlled by `enable_cnn_postprocess`)
- Config source: `eval_compare` in `configs/default.yaml`
- Switch:
  - `enable_cnn_postprocess=false`: run baseline-only behavior while keeping A/B comparable fields
  - `enable_cnn_postprocess=true`: require valid checkpoint and run CNN post-processing branch
- Main output files:
  - `artifacts/eval_compare/compare_points.csv`
  - `artifacts/eval_compare/compare_summary.json`
- Per-point minimum fields:
  - `task`, `decoder_type`, `iter_num`, `snr_db`, `esn0_db`, `seed`, `timestamp`
  - `backend_requested`, `backend_active`, `cnn_enabled`
  - `total_bits`, `pre_errors`
  - `post_errors_ibdd`, `post_errors_ibdd_cnn`
  - `pre_fec_ber`, `post_fec_ber_ibdd`, `post_fec_ber_ibdd_cnn`
  - `gain_abs` (= `post_fec_ber_ibdd - post_fec_ber_ibdd_cnn`)

## Compare Policy Evaluation Contract (Research v1)
- Script: `scripts/demo_compare_policy_eval.py`
- Pipeline:
  - shared channel path per frame
  - iBDD baseline + policy-driven iBDD+CNN branch
- Policies:
  - `flip_all`: flip all bits where model predicts unresolved (`prob>=0.5`)
  - `flip_confident`: flip only bits above configured threshold
- Main output files:
  - `artifacts/eval_compare_policy/policy_points.csv`
  - `artifacts/eval_compare_policy/policy_summary.json`
- Per-point minimum fields:
  - `task`, `decoder_type`, `iter_num`, `policy`, `threshold`
  - `snr_db`, `esn0_db`, `seed`, `timestamp`
  - `total_bits`, `frame_count`, `pre_errors`, `post_errors_ibdd`, `post_errors_ibdd_cnn`
  - `pre_fec_ber`, `post_fec_ber_ibdd`, `post_fec_ber_ibdd_cnn`, `gain_abs`, `stop_reason`

## Report Aggregation Contract (Research v1)
- Script: `scripts/demo_report.py`
- Inputs (default):
  - `artifacts/eval_no_spr/curve_points.csv`
  - `artifacts/eval_compare/compare_points.csv`
  - `artifacts/eval_compare_policy/policy_points.csv`
- Outputs:
  - `artifacts/report/summary_table.csv`
  - `artifacts/report/report_summary.json`
  - `artifacts/report/ber_vs_snr.png`
  - `artifacts/report/ber_vs_esn0.png`
  - `artifacts/report/gain_vs_threshold.png`
- Summary table long-format minimum columns:
  - `source`, `branch`, `snr_db`, `esn0_db`, `threshold`
  - `metric_name`, `metric_value`
  - `task`, `decoder_type`, `iter_num`, `seed`, `timestamp`, `source_path`

## Freeze Bundle (Research v1)
- Config:
  - `configs/freeze_oif_mainline.yaml`
- One-click pipeline script:
  - `scripts/demo_freeze_pipeline.py`
- Pipeline in one run:
  - no-spr baseline
  - compare with `cnn_enabled=false`
  - compare with `cnn_enabled=true`
  - compare-policy + report aggregation
- Main outputs under:
  - `artifacts/freeze_oif_mainline/`
  - includes `pipeline_summary.json`, report plots, and bundle manifest

## Run Manifest Contract (Research v1)
- Manifest output directory (default): `artifacts/manifests`
- Demos write one manifest json per run when `manifest.enabled=true`.
- Core fields:
  - `run_id`, `task`, `timestamp`, `project_name`
  - `config_ref` / `config_snapshot`
  - `runtime_meta` (`seed`, `decoder_type`, `iter_num`, `device`, `dtype`)
  - `checkpoint_path`
  - `artifact_inputs[]`, `artifact_outputs[]`
  - `dependency_runs[]` (used by report linking)
  - `git_commit` (optional)

## Component Backend Contract (Research v1)
- Config source: `component_code` in `configs/default.yaml`
- Fields:
  - `backend`: `placeholder` | `real_ebch`
  - `strict_backend`: when `true`, unavailable `real_ebch` raises clear error
  - `device`, `dtype`
- Builder API:
  - `build_component_code(ComponentCodeConfig) -> ComponentCode`
  - `get_component_code_build_meta(codec) -> dict`
- Fallback behavior:
  - request `real_ebch` + runtime-unavailable + `strict_backend=false`
  - automatically fallback to `placeholder` and record fallback reason in build meta

## Alignment Gates Contract (Research v1)
- Config source: `alignment` in `configs/default.yaml`
- Fields:
  - `enabled`
  - `fail_on_error`
  - `output_path`
- APIs:
  - `run_alignment_gates(...) -> AlignmentReport`
  - `write_alignment_report(...) -> json path`
- Implemented gates:
  - `ebch_vector_consistency_gate` (research fixed vectors for `real_ebch`)
  - `component_params_gate` (`n=256`, `k=239`)
  - `ofec_mapping_gate` (`coverage==2` + mapping consistency checks)
  - `ofec_clause_mapping_output_order_gate` (`{R,C,r,c}` inverse + flattened stream order)
  - `ibdd_status_conservation_gate` (per-iter and total row/col status sum invariants)

## TODO (Tracked Research Gaps)
- [ ] TODO(standard-gap): replace current research fixed vectors with official OIF-800ZR conformance vectors from independent reference
- [ ] TODO(standard-gap): align exact OFEC weaving/interleaving and parity placement to OIF-800ZR normative `{R,C,r,c}` detail level
- [ ] TODO(standard-gap): align iBDD schedule/update policy and failure/SPR semantics with standards-aligned OFEC mapping behavior
- [ ] TODO(research-simplification): current OFEC encoder places row/column info bits in leading systematic positions with zero padding
- [ ] TODO(research-simplification): unresolved labels currently include coarse decode-failure placeholders inherited from iBDD failure map
- [ ] TODO(research-simplification): current cnn_data uses direct bit-plane features without soft reliability channels
- [ ] TODO(research-simplification): CNN v1 uses unweighted/weakly weighted BCE defaults and may underfit sparse unresolved positives
- [ ] TODO(research-simplification): No-SPR evaluation currently modulates only `B x N` hard-bit plane, not full standards-faithful coded stream waveform
- [ ] TODO(research-simplification): compare branch currently applies direct bit-flip at `pred_mask==1` without confidence-gated policy
- [ ] TODO(research-simplification): compare-policy branch uses raw probability thresholding and lacks calibration-aware confidence policy
- [ ] TODO(research-simplification): report plots currently prioritize deterministic utility over publication-grade styling and uncertainty overlays
- [ ] TODO(research-simplification): one-click freeze pipeline may bootstrap a random CNN checkpoint for smoke reproducibility when no trained checkpoint is found
- [ ] TODO(research-simplification): manifest currently stores core file-path provenance only; environment/package hashes are not captured yet
- [ ] TODO(research-simplification): current `real_ebch` is an internal bounded-distance implementation and not yet externally cross-validated against independent OIF conformance vectors
- [ ] TODO(research-simplification): alignment gates currently enforce structural/count invariants first; deeper standards-semantics gates are pending
- [ ] TODO(research-simplification): CPU-only path in current demos; PyTorch tensorized/GPU path is deferred to later tasks
- [ ] Improve No-SPR curve fidelity and stopping policy for low-BER regime

## References (User-Provided)
- `7_缂栫粐鐮乢2024_800G_OIF-800ZR-01.0.pdf`
- `Open ROADM鏍囧噯OFEC鐮佸湪300 Gbit_s FPGA绯荤粺涓殑楠岃瘉.pdf`
- `OpenROADM_MSA 6.0 W-Port Digital Specification_Rev_1.0.1 (1).pdf`
- `璁瞖BCH瑙ｇ爜_鍙儨鍙涔樼Н鐮佹病璁茬紪缁囩爜_1610.06050v2.pdf`
- `缁勪細10-oFEC缂栫爜鍜岃В鐮?md`
