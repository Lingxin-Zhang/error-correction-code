# PROJECT_LOG

## 2026-02-24 - Subtask A
- Initialized repository scaffold:
  - `src/`, `tests/`, `configs/`, `scripts/`, `docs/`, `artifacts/`
- Added Python project config: `pyproject.toml`.
- Added config module and conversion utility:
  - YAML load
  - `SimulationConfig`
  - `snr_db_to_esn0_db`
- Added CLI dry-run entry and env-check script.
- Added initial tests for config/CLI.

Verification:
- `python -m pytest tests/test_config_and_cli.py -q` -> pass
- `python -m ofec_research.cli --config configs/default.yaml --dry-run` -> JSON output

Next suggestion:
- Execute Subtask B and lock research terminology/scope docs.

## 2026-02-24 - Subtask B
- Completed research documentation baseline:
  - scope boundary
  - terminology contract
  - TODO policy for standard gaps/research simplification
- Updated `README.md` to include:
  - hard constraints
  - metrics/output schema contract
  - tracked TODO list
- Added `docs/research_spec.md` as phase-1 source-of-truth spec.

Verification:
- Checked document presence and readability.

Next suggestion:
- Execute Subtask D:
  - implement component-code adapter for `eBCH(256,239)`
  - enforce 3-state BDD output interface.

## 2026-02-24 - Subtask D
- Added component-code module baseline:
  - `BDDStatus` enum with:
    - `valid_codeword`
    - `corrected`
    - `decode_failure`
  - `ComponentCode` abstract interface:
    - `encode(info_bits)`
    - `bdd_decode(codeword_bits_hard) -> (decoded_bits, status, error_locations, meta)`
- Added runnable adapter:
  - `PlaceholderEBCH256239Adapter` with shape `n=256`, `k=239`
  - deterministic placeholder linear-code BDD behavior for pipeline integration
- Marked standards gap TODO in code and README:
  - replace placeholder with real eBCH(256,239) library-backed adapter
- Added tests:
  - status enum contract
  - interface implementation
  - three BDD states coverage

Verification:
- `python -m pytest tests/test_component_code.py -q` -> 5 passed
- `python -m pytest -q` -> 8 passed

Next suggestion:
- Start Subtask E:
  - integrate component adapter into OFEC topology scaffolding
  - implement HD-only iBDD loop with per-iteration status statistics.

## 2026-02-24 - Subtask E (Research OFEC task-2: topology/data-structure/encode-only)
- Implemented OFEC encode-side core modules:
  - `src/ofec_research/ofec/encoder.py`
  - `src/ofec_research/run_metadata.py`
  - `scripts/demo_ofec_encode.py`
- Added OFEC data structures:
  - `OFECConfig` (component params + topology + seed/dtype/device)
  - `OFECMapping` (stable forward/reverse mapping for later iBDD/CNN indexing)
  - `OFECEncodedBlock` (info matrix + row/col codewords + flattened buffer)
  - `CoverageReport`
- Added mapping/consistency tools:
  - `render_mapping_summary(...)`
  - `validate_double_coverage(...)` to enforce double-protection (`coverage == 2`)
- Implemented research OFEC encoding path:
  - row/column component encoding via `ComponentCode.encode(...)` only
  - no direct dependence on backend BCH library APIs
- Added reproducibility skeleton:
  - metadata writer `write_run_metadata(...)` with required fields + timestamp
  - demo writes `task=ofec_encode_only` metadata to `artifacts/`

Code/doc consistency notes:
- Found mismatch before implementation:
  - tests and `ofec.__init__` imported `ofec_research.ofec.encoder` and `ofec_research.run_metadata`
  - files did not exist in source tree
- Resolution:
  - implemented missing modules and aligned with existing tests
  - treated codebase runtime consistency as source of truth

Verification:
- `python -m pytest tests/test_ofec_encode.py -q` -> `4 passed`
- `python -m pytest -q` -> `12 passed`
- `$env:PYTHONPATH='src'; python scripts/demo_ofec_encode.py` -> success
  - output includes mapping summary, shape checks, and metadata file path

Next suggestion:
- Start Subtask F (HD-only iBDD main loop):
  - consume current stable mapping for row/column iteration
  - propagate `BDDStatus` per-iteration statistics
  - add failure-flag maps to prepare residual/stall sample mining.

## 2026-02-25 - Subtask E refinement (research OFEC task-2 hardening)
- Re-validated source-of-truth docs and code status before changes:
  - `README.md`, `memory.md`, `PROJECT_LOG.md`
  - `src/`, `tests/`, `scripts/`, `configs/`
- No new doc/code contradiction found in this round.
- Added config-side OFEC section in `configs/default.yaml`:
  - `component_n`, `component_k`, `component_t`, `B`, `N`, `dtype`, `device`
- Added app-level config loader in `src/ofec_research/config.py`:
  - `OFECConfigView`, `AppConfig`, `load_app_config(...)`
  - kept backward compatibility for existing `load_config(...)`
- Strengthened OFEC mapping diagnostics in `src/ofec_research/ofec/encoder.py`:
  - `CoverageReport` now includes per-bit `coverage_count`
  - `validate_double_coverage(...)` now explicitly checks each bit has coverage count == 2
  - added point-query helpers:
    - `render_bit_mapping(...)`
    - `render_component_coverage(...)`
- Updated exports in `src/ofec_research/ofec/__init__.py` for new helpers.
- Updated `scripts/demo_ofec_encode.py`:
  - reads OFEC params from config instead of hardcoded `B=16`, `N=128`
  - prints point-query mapping diagnostics and double-coverage result
- Added tests:
  - `tests/test_config_and_cli.py::test_load_app_config_reads_ofec_section`
  - `tests/test_ofec_encode.py::test_mapping_debug_helpers_return_expected_text`
  - strengthened coverage assertion (`coverage_count == 2` for all bits)

Verification:
- Planned:
  - `python -m pytest tests/test_config_and_cli.py tests/test_ofec_encode.py -q`
  - `python -m pytest -q`
  - `$env:PYTHONPATH='src'; python scripts/demo_ofec_encode.py`

Next suggestion:
- Start Subtask F (HD-only iBDD main loop):
  - iterate row/column component decoding using current stable mapping
  - collect per-iteration `BDDStatus` statistics
  - materialize failure-flag map for residual/stall sample mining.

## 2026-02-25 - Subtask F (Research OFEC HD-only iBDD loop)
- Implemented iBDD core module:
  - `src/ofec_research/ibdd/runner.py`
  - `src/ofec_research/ibdd/__init__.py`
- Added iBDD runtime structures:
  - `IBDDConfig` (iter_num/seed/decoder_type/device/dtype/early_stop)
  - `IBDDResult` (hard bits before/after, per-iter stats, totals, failure-map placeholder)
- Implemented HD-only iBDD main loop:
  - row/column alternating component decoding
  - unified decode call via `ComponentCode.bdd_decode(...)`
  - per-iteration row/col status statistics for:
    - `valid_codeword`
    - `corrected`
    - `decode_failure`
  - optional early-stop when one full iteration has zero correction
- Added reproducibility/config integration:
  - extended config loader with `ibdd` section (`IBDDConfigView`)
  - updated `configs/default.yaml` with explicit iBDD config block
- Added tests:
  - `tests/test_ibdd_runner.py` (shape/iter, status stats, seed reproducibility, early-stop, metadata fields)
  - updated `tests/test_config_and_cli.py` to validate ibdd config loading
- Added minimal iBDD demo:
  - `scripts/demo_ibdd.py`
  - pipeline: `encode -> inject deterministic flips -> iBDD -> status print -> metadata`

Code/doc consistency notes:
- Re-checked `README.md` / `PROJECT_LOG.md` / `memory.md` vs source tree before implementation.
- No new contradiction found in this round.

Verification:
- `python -m pytest tests/test_ibdd_runner.py -q` -> `5 passed`
- `python -m pytest tests/test_config_and_cli.py tests/test_ibdd_runner.py -q` -> `9 passed`
- `python -m pytest -q` -> `19 passed`
- `$env:PYTHONPATH='src'; python scripts/demo_ibdd.py` -> success
  - `executed_iters: 2`
  - `stopped_early: True`
  - metadata written to `artifacts/`

Next suggestion:
- Start residual/stall mining scaffold:
  - refine failure-map semantics from coarse row/col marking to bit-level categories
  - persist per-iteration traces for dataset generation
  - prepare mask/feature contract for CNN v1.

## 2026-02-25 - Subtask G (Residual/Stall mining scaffold)
- Re-validated source-of-truth docs and code status before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented mining module:
  - `src/ofec_research/mining/pipeline.py`
  - `src/ofec_research/mining/__init__.py`
- Added mining data structures:
  - `MiningConfig`
  - `MiningSample`
- Added bit-level label construction:
  - `corrected_mask`
  - `unresolved_mask`
  - `normal_mask`
- Upgraded iBDD iteration trace payload in `IBDDRunner`:
  - keep row/col status stats
  - add per-iteration bit-change summary (`changed_bits`, `one_to_zero`, `zero_to_one`)
- Added export interface:
  - `export_mining_sample(...)` to NPZ with fixed contract fields
  - metadata includes required fields:
    - `task`, `decoder_type`, `iter_num`, `snr_db`, `esn0_db`, `seed`, `sample_id`, `timestamp`
- Extended configuration:
  - `configs/default.yaml` add `mining` section
  - `src/ofec_research/config.py` add `MiningConfigView` and `app.mining`
- Added demo:
  - `scripts/demo_mining.py`
  - pipeline: `encode -> iBDD -> mining labels -> npz export`
- Added tests:
  - `tests/test_mining_pipeline.py`:
    - bit-level label shape/value
    - export metadata completeness
    - seed reproducibility
    - corrected-count consistency vs iBDD corrected events
  - updated `tests/test_config_and_cli.py` to validate mining config loading

Verification:
- `python -m pytest tests/test_mining_pipeline.py -q` -> pass
- `python -m pytest tests/test_mining_pipeline.py tests/test_ibdd_runner.py tests/test_config_and_cli.py -q` -> `13 passed`
- `python -m pytest -q` -> `23 passed`
- `$env:PYTHONPATH='src'; python scripts/demo_mining.py` -> success
  - sample exported to `artifacts/mining/sample_<sample_id>.npz`

Next suggestion:
- Start subtask H (CNN dataset/dataloader preparation):
  - define train/val split for mining NPZ samples
  - implement tensor conversion and normalization
  - lock dataset contract for CNN v1 training.

## 2026-02-25 - Subtask H (CNN dataset and dataloader scaffold)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented cnn_data module:
  - `src/ofec_research/cnn_data/dataset.py`
  - `src/ofec_research/cnn_data/__init__.py`
- Added data API primitives:
  - `build_sample_index(data_dir)`
  - `split_index(index, val_ratio, seed)`
  - `MiningTorchDataset`
  - `build_dataloaders(...)`
- Added feature/label modes:
  - feature: `before_after`, `before_after_xor`
  - label: `unresolved`, `corrected`
- Added robust NPZ contract checks:
  - clear error on missing required fields
- Added config integration:
  - `configs/default.yaml` add `cnn_data` section
  - `src/ofec_research/config.py` add `CnnDataConfigView` and `app.cnn_data`
- Added demo script:
  - `scripts/demo_dataloader.py`
  - auto-generates minimum mining samples when data dir has too few files
- Added tests:
  - `tests/test_cnn_data.py`:
    - sample indexing and split reproducibility
    - dataset output shape/type
    - dataloader iteration and batch shape
    - invalid sample missing fields error
    - mining NPZ contract alignment
  - updated `tests/test_config_and_cli.py` for `cnn_data` config loading

Verification:
- `python -m pytest tests/test_cnn_data.py tests/test_config_and_cli.py -q` -> `9 passed`
- `python -m pytest -q` -> `28 passed`
- `$env:PYTHONPATH='src'; python scripts/demo_dataloader.py` -> success
  - train batch shape and val batch shape printed as expected

Next suggestion:
- Start subtask I (CNN v1 model/training skeleton):
  - define baseline segmentation model
  - wire training loop, loss, and metrics on unresolved mask
  - output reproducible checkpoints and eval reports.

## 2026-02-25 - Subtask I (CNN v1 training + inference closure)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented CNN v1 module:
  - `src/ofec_research/cnn_v1/model.py`
  - `src/ofec_research/cnn_v1/metrics.py`
  - `src/ofec_research/cnn_v1/train.py`
  - `src/ofec_research/cnn_v1/infer.py`
  - `src/ofec_research/cnn_v1/__init__.py`
- Added capabilities:
  - lightweight 2D CNN (`B,C,H,W -> B,1,H,W`)
  - train/val loop with `BCEWithLogitsLoss`
  - metrics: `precision`, `recall`, `f1`
  - checkpoint save/load (`best.pt` by best `val_f1`)
  - inference export (`pred_mask`, `prob_map`, `meta_json`) + summary json
- Added config integration:
  - `configs/default.yaml` add `cnn_train` section
  - `src/ofec_research/config.py` add `CnnTrainConfigView` and `app.cnn_train`
- Added runnable scripts:
  - `scripts/train_cnn_v1.py`
  - `scripts/infer_cnn_v1.py`
- Added tests:
  - `tests/test_cnn_v1.py`:
    - model forward shape
    - single-step train loss validity
    - metrics correctness check
    - checkpoint save/load
    - inference output contract
    - training output artifact checks
  - updated `tests/test_config_and_cli.py` for `cnn_train` config section

Verification:
- `python -m pytest -q` -> `34 passed`
- `$env:PYTHONPATH='src'; python scripts/train_cnn_v1.py` -> success
  - `best_checkpoint: artifacts\cnn_v1\best.pt`
  - `metrics_path: artifacts\cnn_v1\train_metrics.json`
- `$env:PYTHONPATH='src'; python scripts/infer_cnn_v1.py` -> success
  - `summary_path: artifacts\cnn_v1\predictions\infer_summary.json`
  - predictions exported for all indexed samples

Next suggestion:
- Start subtask J (No-SPR baseline trend and evaluation harness):
  - run SNR sweep and collect pre/post-FEC trend
  - integrate CNN post-processing as optional branch
  - compare HD-only iBDD vs iBDD+CNN with aligned metadata contracts.

## 2026-02-25 - Subtask J (No-SPR baseline evaluation scaffold)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented evaluation module:
  - `src/ofec_research/eval/no_spr.py`
  - `src/ofec_research/eval/__init__.py`
- Added evaluation data structures and APIs:
  - `EvalConfig`, `EvalPointResult`, `EvalRunResult`
  - `run_no_spr_sweep(...)`
  - `export_no_spr_results(...)`
  - `compute_ber(...)`
- Implemented research No-SPR pipeline:
  - `OFEC encode -> 16QAM -> AWGN -> hard decision -> HD-only iBDD`
  - per-SNR multi-frame accumulation for:
    - `pre_fec_ber`
    - `post_fec_ber`
    - `frame_error_rate`
- Added artifact contract:
  - `artifacts/eval_no_spr/curve_points.csv`
  - `artifacts/eval_no_spr/run_summary.json`
- Added config integration:
  - `configs/default.yaml` add `eval_no_spr` section
  - `src/ofec_research/config.py` add `EvalNoSPRConfigView` and `app.eval_no_spr`
- Added demo:
  - `scripts/demo_no_spr_eval.py`
- Added tests:
  - `tests/test_eval_no_spr.py`:
    - SNR sweep point count/shape
    - CSV/JSON field completeness
    - seed reproducibility
    - BER formula correctness
    - metadata completeness
  - updated `tests/test_config_and_cli.py` for `eval_no_spr` config loading

Verification:
- `python -m pytest tests/test_eval_no_spr.py -q` -> `5 passed`
- `python -m pytest tests/test_config_and_cli.py -q` -> `4 passed`
- `python -m pytest -q` -> pass
- `$env:PYTHONPATH='src'; python scripts/demo_no_spr_eval.py` -> success
  - curve and summary artifacts written to `artifacts/eval_no_spr/`

Next suggestion:
- Start subtask K (iBDD+CNN comparison harness):
  - use shared SNR sweep/metrics framework
  - add optional CNN post-processing branch after iBDD
  - export side-by-side comparison table for baseline vs CNN-assisted.

## 2026-02-25 - Subtask K (iBDD vs iBDD+CNN compare scaffold)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented compare-eval module:
  - `src/ofec_research/eval/compare.py`
  - extended `src/ofec_research/eval/__init__.py`
- Added compare data structures and APIs:
  - `CompareEvalConfig`, `ComparePointResult`, `CompareEvalRunResult`
  - `run_compare_sweep(...)`
  - `export_compare_results(...)`
- Implemented shared-frame dual-branch evaluation:
  - branch-A: HD-only iBDD baseline
  - branch-B: iBDD + CNN v1 post-processing (checkpoint inference)
  - metrics:
    - `pre_fec_ber`
    - `post_fec_ber_ibdd`
    - `post_fec_ber_ibdd_cnn`
    - `gain_abs`
- Added compare artifacts contract:
  - `artifacts/eval_compare/compare_points.csv`
  - `artifacts/eval_compare/compare_summary.json`
- Added config integration:
  - `configs/default.yaml` add `eval_compare` section
  - `src/ofec_research/config.py` add `EvalCompareConfigView` and `app.eval_compare`
- Added demo:
  - `scripts/demo_compare_eval.py`
- Added tests:
  - `tests/test_eval_compare.py`:
    - compare sweep shape/point checks
    - csv/json field completeness
    - seed reproducibility
    - branch consistency constraints
    - missing/bad checkpoint error checks
  - updated `tests/test_config_and_cli.py` for `eval_compare` config loading

Verification:
- `python -m pytest tests/test_eval_compare.py -q` -> `5 passed`
- `python -m pytest tests/test_config_and_cli.py -q` -> `4 passed`
- `python -m pytest -q` -> pass
- `$env:PYTHONPATH='src'; python scripts/demo_compare_eval.py` -> success
  - compare artifacts written under `artifacts/eval_compare/`

Next suggestion:
- Start subtask L (compare-policy refinement + low-BER run strategy):
  - add confidence-gated CNN bit-flip policy and threshold sweep
  - add longer-frame/stop-by-error strategy for low-BER curve stability
  - prepare standards-alignment checklist for compare metrics.

## 2026-02-25 - Subtask L (Compare-policy + low-BER stabilization scaffold)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented compare-policy module:
  - `src/ofec_research/eval/compare_policy.py`
  - extended `src/ofec_research/eval/__init__.py`
- Added policy evaluation structures and APIs:
  - `ComparePolicyConfig`, `PolicyPointResult`, `ComparePolicyRunResult`
  - `run_compare_policy_sweep(...)`
  - `export_compare_policy_results(...)`
- Added post-processing policy options:
  - `flip_all`
  - `flip_confident`
- Added threshold sweep support:
  - `cnn_threshold_list` per SNR point
- Added low-BER stabilization controls:
  - `min_frames_per_snr`, `max_frames_per_snr`
  - optional `stop_by_error_count`
  - per-point `stop_reason` output
- Added config integration:
  - `configs/default.yaml` add `eval_compare_policy` section
  - `src/ofec_research/config.py` add `EvalComparePolicyConfigView` and `app.eval_compare_policy`
- Added demo:
  - `scripts/demo_compare_policy_eval.py`
- Added tests:
  - `tests/test_eval_compare_policy.py`:
    - policy switch checks (`flip_all` vs `flip_confident`)
    - threshold-scan point-count checks
    - stop-by-error behavior checks
    - seed reproducibility
    - csv/json field completeness
    - checkpoint error-path checks
  - updated `tests/test_config_and_cli.py` for `eval_compare_policy` loading

Verification:
- `python -m pytest tests/test_eval_compare_policy.py -q` -> `6 passed`
- `python -m pytest tests/test_config_and_cli.py -q` -> `4 passed`
- `python -m pytest -q` -> pass
- `$env:PYTHONPATH='src'; python scripts/demo_compare_policy_eval.py` -> success
  - policy artifacts written under `artifacts/eval_compare_policy/`

Next suggestion:
- Start subtask M (report-ready evaluation aggregation):
  - aggregate no-spr / compare / compare-policy outputs into unified tables
  - add plotting scripts for BER-vs-SNR and gain-vs-threshold
  - freeze experiment manifest for reproducible report generation.

## 2026-02-25 - Subtask M (Report aggregation and plotting scaffold)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented report module:
  - `src/ofec_research/report/aggregate.py`
  - `src/ofec_research/report/__init__.py`
- Added report structures and APIs:
  - `ReportConfig`
  - `run_report_aggregation(...)`
- Added unified long-format summary schema across:
  - no-spr (`curve_points.csv`)
  - compare (`compare_points.csv`)
  - compare-policy (`policy_points.csv`)
- Added outputs:
  - `artifacts/report/summary_table.csv`
  - `artifacts/report/report_summary.json`
  - `artifacts/report/ber_vs_snr.png`
  - `artifacts/report/gain_vs_threshold.png`
- Added config integration:
  - `configs/default.yaml` add `report` section
  - `src/ofec_research/config.py` add `ReportConfigView` and `app.report`
- Added demo:
  - `scripts/demo_report.py`
- Added tests:
  - `tests/test_report_aggregation.py`:
    - input loading + field validation
    - summary/plot output existence and schema checks
    - missing-field error clarity
    - repeatability check
  - updated `tests/test_config_and_cli.py` for `report` config loading

Verification:
- `python -m pytest tests/test_report_aggregation.py -q` -> `3 passed`
- `python -m pytest tests/test_config_and_cli.py -q` -> `4 passed`
- `python -m pytest -q` -> pass
- `$env:PYTHONPATH='src'; python scripts/demo_report.py` -> success
  - report artifacts written under `artifacts/report/`

Next suggestion:
- Start subtask N (experiment manifest and reproducibility lock):
  - persist run-manifest with config snapshots/checkpoint fingerprints
  - add report index tying artifacts to exact manifests
  - prepare final baseline comparison package for paper/report writing.

## 2026-02-25 - Subtask N (Run manifest and reproducibility lock scaffold)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented manifest module:
  - `src/ofec_research/manifest/core.py`
  - `src/ofec_research/manifest/__init__.py`
- Added manifest structures and APIs:
  - `ManifestConfig`
  - `RunManifest`
  - `create_run_manifest(...)`
  - `write_run_manifest(...)`
  - `load_run_manifest(...)`
  - `link_report_to_runs(...)`
- Added config integration:
  - `configs/default.yaml` add `manifest` section
  - `src/ofec_research/config.py` add `ManifestConfigView` and `app.manifest`
- Added script integration (non-breaking; extra manifest output):
  - `scripts/demo_no_spr_eval.py`
  - `scripts/demo_compare_eval.py`
  - `scripts/demo_compare_policy_eval.py`
  - `scripts/demo_report.py`
  - each now prints `manifest_json: ...` when enabled
- Added tests:
  - `tests/test_manifest.py`:
    - manifest write/load field completeness
    - repeatability for stable fields
    - report->upstream run linking
    - clear error paths
  - updated `tests/test_config_and_cli.py` for `manifest` config loading

Verification:
- `python -m pytest tests/test_manifest.py -q` -> `4 passed`
- `python -m pytest tests/test_config_and_cli.py -q` -> `4 passed`
- `python -m pytest -q` -> pass
- `$env:PYTHONPATH='src'; python scripts/train_cnn_v1.py; python scripts/demo_no_spr_eval.py; python scripts/demo_compare_eval.py; python scripts/demo_compare_policy_eval.py; python scripts/demo_report.py` -> success
  - manifests written to `artifacts/manifests/`

Next suggestion:
- Start subtask O (standards-alignment gap execution plan):
  - prioritize real eBCH backend replacement
  - define OFEC mapping alignment checkpoints (`{R,C,r,c}`)
  - add standards-oriented validation gates for iBDD/SPR semantics.

## 2026-02-25 - Subtask O (Standards-alignment entry: pluggable backend + gates)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Implemented pluggable component-code backend scaffold:
  - `src/ofec_research/component_code/factory.py`
  - `src/ofec_research/component_code/real_ebch.py`
  - updated `src/ofec_research/component_code/__init__.py`
- Added backend configuration + runtime behavior:
  - `ComponentCodeConfig` (`backend`, `strict_backend`, `device`, `dtype`)
  - supported backend ids:
    - `placeholder`
    - `real_ebch` (dependency-probed research skeleton)
  - strict/fallback policy:
    - dependency missing + `strict_backend=true` -> clear runtime error
    - dependency missing + `strict_backend=false` -> fallback to placeholder + warning/meta
- Implemented alignment gates module:
  - `src/ofec_research/alignment/gates.py`
  - `src/ofec_research/alignment/__init__.py`
  - data structures:
    - `AlignmentGateResult`
    - `AlignmentReport`
    - `AlignmentConfig`
  - gates:
    - `component_params_gate` (`n=256`, `k=239`)
    - `ofec_mapping_gate` (`coverage==2` + mapping consistency)
    - `ibdd_status_conservation_gate` (row/col status count conservation)
  - report export:
    - `write_alignment_report(...)` -> JSON
- Added config integration:
  - `configs/default.yaml` add `component_code` and `alignment` sections
  - `src/ofec_research/config.py` add:
    - `ComponentCodeConfigView`
    - `AlignmentConfigView`
    - `app.component_code`
    - `app.alignment`
- Integrated demo path (minimum requested):
  - updated `scripts/demo_no_spr_eval.py`:
    - uses backend factory instead of hardcoded placeholder adapter
    - writes/prints alignment report path when enabled
    - enforces optional `alignment.fail_on_error`
    - includes backend selection meta in manifest runtime metadata
- Added tests:
  - `tests/test_component_code_factory.py`
    - backend select/fallback behavior
    - strict mode missing dependency error
  - `tests/test_alignment_gates.py`
    - pass/fail behavior and JSON report write
  - `tests/test_demo_no_spr_smoke.py`
    - demo smoke path includes alignment report output
  - updated `tests/test_config_and_cli.py`
    - config loading checks for `component_code` and `alignment`

Verification:
- `python -m pytest tests/test_component_code_factory.py tests/test_alignment_gates.py tests/test_demo_no_spr_smoke.py tests/test_config_and_cli.py -q` -> `10 passed`
- `python -m pytest tests/test_component_code.py tests/test_eval_no_spr.py -q` -> `10 passed`
- `python -m pytest -q` -> `63 passed`
- `$env:PYTHONPATH='src'; python scripts/demo_no_spr_eval.py` -> success
  - prints:
    - `component_backend: ...`
    - `alignment_report_json: artifacts\alignment\alignment_report.json`

Next suggestion:
- Start subtask P (real eBCH backend deep integration):
  - replace `real_ebch` skeleton delegate with true backend encode/BDD path
  - add backend parity/decoding equivalence tests against reference vectors
  - extend alignment gates with standards-semantics checks beyond count invariants.

## 2026-02-25 - Task A (OIF-800ZR mainline core chain)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Upgraded real component-code path:
  - replaced `src/ofec_research/component_code/real_ebch.py` delegate skeleton
  - implemented internal eBCH-like `n=256, k=239` bounded-distance path
  - maintained unified interface:
    - `encode(info_bits)`
    - `bdd_decode(codeword_bits_hard)`
  - preserved 3-state status behavior:
    - `valid_codeword`
    - `corrected`
    - `decode_failure`
- Strengthened backend factory coverage:
  - active-path test for `backend=real_ebch`
  - strict/fallback behavior tests retained (via controlled availability patch in tests)
- OIF mapping semantics hardening:
  - added symbolic OIF coordinate object `{R,C,r,c}` in OFEC mapping
  - extended mapping consistency checks to include OIF coordinate consistency
  - updated debug rendering to show OIF coordinates per bit
- Config and default mainline update:
  - `ofec.standard_profile: oif_800zr`
  - `component_code.backend: real_ebch` as default path
- End-to-end no-spr pipeline metadata extension:
  - per-point output now includes `backend_requested` / `backend_active`
  - demo prints backend activation and alignment report path
- Added/updated tests:
  - added `tests/test_real_ebch.py`
  - updated `tests/test_component_code_factory.py` (real backend active path)
  - updated `tests/test_ofec_encode.py` (OIF coordinate checks)
  - updated `tests/test_config_and_cli.py` (`ofec.standard_profile`, backend default)

Verification:
- `python -m pytest tests/test_real_ebch.py tests/test_component_code_factory.py -q` -> `8 passed`
- `python -m pytest tests/test_ofec_encode.py tests/test_ibdd_runner.py tests/test_eval_no_spr.py tests/test_alignment_gates.py tests/test_config_and_cli.py -q` -> `21 passed`
- `python -m pytest -q` -> `68 passed`
- `$env:PYTHONPATH='src'; python scripts/demo_no_spr_eval.py` -> success
  - confirms:
    - `component_backend: requested=real_ebch, active=real_ebch, fallback_used=False`
    - `alignment_report_json: artifacts\alignment\alignment_report.json`
    - no-spr artifacts + manifest written

Next suggestion:
- Start Task B (evaluation hardening and stop-criteria stabilization):
  - extend low-BER confidence/repeatability strategy on OIF mainline
  - lock final comparison/report artifacts for stage freeze.

## 2026-02-25 - Task B (OIF-800ZR no-CNN evaluation hardening)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Hardened no-spr evaluation config and runtime:
  - `EvalConfig` extended with stop-policy fields:
    - `min_frames_per_snr`
    - `max_frames_per_snr`
    - `stop_by_error_count`
  - added runtime checks:
    - `min_frames_per_snr > 0`
    - `max_frames_per_snr >= min_frames_per_snr`
    - `stop_by_error_count > 0` when configured
- Implemented low-BER stabilization stop policy in no-spr sweep:
  - always run at least `min_frames_per_snr`
  - stop early when `post_errors >= stop_by_error_count` (if enabled)
  - otherwise stop at `max_frames_per_snr`
  - export per-point `stop_reason`
- Strengthened no-spr output contract:
  - per-point fields now include:
    - `backend_requested`
    - `backend_active`
    - `stop_reason`
  - summary includes configured stop-policy values
- Updated config integration:
  - `configs/default.yaml`:
    - `eval_no_spr.min_frames_per_snr`
    - `eval_no_spr.max_frames_per_snr`
    - `eval_no_spr.stop_by_error_count`
  - `src/ofec_research/config.py` parses new fields into `EvalNoSPRConfigView`
- Updated demo:
  - `scripts/demo_no_spr_eval.py` prints first-point `frame_count` and `stop_reason`
- Updated tests:
  - `tests/test_eval_no_spr.py`:
    - stop-policy behavior
    - csv/json contract completeness (including stop_reason/backend fields)
    - reproducibility and metric checks
  - `tests/test_config_and_cli.py`:
    - eval_no_spr stop-policy config load checks

Verification:
- `python -m pytest tests/test_eval_no_spr.py tests/test_config_and_cli.py -q` -> `10 passed`
- `python -m pytest -q` -> `68 passed`
- `$env:PYTHONPATH='src'; python scripts/demo_no_spr_eval.py` -> success
  - confirms backend meta + stop_reason in output

Next suggestion:
- Stage freeze candidate:
  - current OIF mainline chain is reproducible and test-covered for no-CNN path
  - optional next step is final packaging/freeze checklist rather than new feature work.

## 2026-02-25 - Task C (Optional CNN postprocess toggle on compare path)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found in this round
- Added compare-path switch control:
  - `eval_compare.enable_cnn_postprocess` in `configs/default.yaml`
  - `src/ofec_research/config.py` parse + expose in `EvalCompareConfigView`
- Updated compare runner behavior in `src/ofec_research/eval/compare.py`:
  - `enable_cnn_postprocess=true`:
    - load checkpoint and run CNN mask postprocess branch
  - `enable_cnn_postprocess=false`:
    - skip checkpoint/model load
    - set cnn-branch bits equal to iBDD output (baseline mirror)
  - keeps same-frame A/B comparability (single shared frame/channel path)
- Extended compare output contract:
  - per-point fields add:
    - `cnn_enabled`
    - `backend_requested`
    - `backend_active`
  - summary adds `cnn_enabled`
- Updated compare demo integration:
  - `scripts/demo_compare_eval.py` now uses component-code factory and prints:
    - `cnn_enabled`
    - backend requested/active status
  - manifest metadata/inputs respect toggle state:
    - CNN disabled: no checkpoint input required
    - CNN enabled: checkpoint path tracked as dependency
- Added/updated tests:
  - `tests/test_eval_compare.py`:
    - `enable_cnn_postprocess=false` runs without checkpoint and mirrors baseline
    - `enable_cnn_postprocess=true` still enforces checkpoint error paths
    - field completeness / reproducibility / consistency checks updated
  - `tests/test_config_and_cli.py`:
    - checks `eval_compare.enable_cnn_postprocess`
  - added `tests/test_demo_compare_smoke.py`

Verification:
- `python -m pytest tests/test_eval_compare.py tests/test_config_and_cli.py tests/test_demo_compare_smoke.py -q` -> `11 passed`
- `python -m pytest -q` -> `71 passed`
- `$env:PYTHONPATH='src'; python scripts/demo_compare_eval.py` -> success
  - confirms:
    - `cnn_enabled=False` (default config)
    - baseline/post-cnn metric parity when CNN disabled

Next suggestion:
- Stage freeze candidate:
  - tasks A/B/C now cover OIF mainline core chain + no-CNN hardening + optional CNN branch control
  - next action can be release/freeze checklist instead of new feature expansion.

## 2026-02-26 - Consistency hardening (eBCH vectors + OFEC clause mapping/output order)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found before this round
- Implemented eBCH vector-level consistency suite:
  - added `src/ofec_research/component_code/vector_suite.py`
  - added `run_research_oif_ebch_vector_suite(codec)` with fixed deterministic vectors:
    - bit-exact encode vector
    - decode vectors: `valid`, `single`, `double`, `boundary`, `triple_failure`
  - exported suite API via `component_code.__init__`
- Implemented OFEC clause-level mapping/output-order validation:
  - added `validate_oif_clause_mapping_and_output_order(...)` in `src/ofec_research/ofec/encoder.py`
  - checks:
    - `{R,C,r,c}` inverse consistency with `bit_id`
    - bit-to-row/col ref semantic consistency
    - flattened output stream order consistency with row/col codeword layout
- Extended alignment gates:
  - added `ebch_vector_consistency_gate`
  - added `ofec_clause_mapping_output_order_gate`
  - alignment report now outputs both gate results
- Added/updated tests:
  - `tests/test_real_ebch.py`:
    - vector suite pass check
    - mismatch detection check
  - `tests/test_ofec_encode.py`:
    - clause mapping/output-order pass check
    - corruption detection check
  - `tests/test_alignment_gates.py`:
    - gate list expanded to 5 gates

Verification:
- `python -m pytest tests/test_real_ebch.py tests/test_ofec_encode.py tests/test_alignment_gates.py -q` -> `15 passed`
- `python -m pytest -q` -> `75 passed, 1 warning`
- `$env:PYTHONPATH='src'; python scripts/demo_no_spr_eval.py` -> success
  - alignment report includes:
    - `ebch_vector_consistency_gate`
    - `ofec_clause_mapping_output_order_gate`

Next suggestion:
- If you want pre-freeze standard confidence:
  - replace research vectors with external independent/OIF official vectors
  - add explicit clause-by-clause OIF text references (section-id -> test-case mapping).

## 2026-02-26 - Freeze usability hardening (Es/N0 plot + one-click bundle + freeze config + CN README)
- Re-validated source-of-truth docs/code before implementation:
  - `README.md`, `PROJECT_LOG.md`, `memory.md`
  - no new doc/code contradiction found before this round
- Implemented report Es/N0 plot output:
  - updated `src/ofec_research/report/aggregate.py`
  - summary schema now carries `esn0_db` in long-format rows
  - added output plot:
    - `ber_vs_esn0.png`
  - updated `scripts/demo_report.py` print/export list accordingly
- Added one-click reproducible freeze bundle script:
  - new `scripts/demo_freeze_pipeline.py`
  - one run covers:
    - no-spr baseline
    - compare with `cnn_enabled=false`
    - compare with `cnn_enabled=true`
    - compare-policy sweep
    - report aggregation
  - outputs unified summary + manifest under `artifacts/freeze_oif_mainline/`
  - supports `--quick` fast smoke mode
  - supports missing-checkpoint bootstrap for smoke reproducibility
- Added freeze config:
  - new `configs/freeze_oif_mainline.yaml`
  - locks OIF mainline defaults and output directories
- Added Chinese README without removing English README:
  - new `README_CN.md`
  - includes project architecture, module map, quick commands, one-click freeze usage
- Added/updated tests:
  - `tests/test_report_aggregation.py`:
    - checks `ber_vs_esn0_png`
    - checks `esn0_db` column in summary table
  - new `tests/test_demo_freeze_pipeline_smoke.py`
  - `tests/test_config_and_cli.py`:
    - added freeze config loading check

Verification:
- `python -m pytest tests/test_report_aggregation.py tests/test_demo_freeze_pipeline_smoke.py tests/test_config_and_cli.py -q` -> `9 passed`
- `python -m pytest -q` -> `77 passed, 1 warning`
- `$env:PYTHONPATH='src'; python scripts/demo_freeze_pipeline.py --config configs/freeze_oif_mainline.yaml --quick` -> success
  - generated:
    - `ber_vs_snr.png`
    - `ber_vs_esn0.png`
    - `pipeline_summary.json`
    - `pipeline manifest`

Next suggestion:
- If you want final stage freeze:
  - run `demo_freeze_pipeline.py` without `--quick`
  - archive `artifacts/freeze_oif_mainline/` as release package.

## 2026-02-26 - iBDD success/failure visualization (truth vs decoded)
- Implemented iBDD visualization module:
  - `src/ofec_research/visualization/ibdd_case.py`
  - `src/ofec_research/visualization/__init__.py`
- Added visualization API:
  - `generate_ibdd_visualization(...)`
  - compares:
    - encoder truth bits (`info_bits_matrix`)
    - `hard_bits_before` (iBDD input)
    - `hard_bits_after` (iBDD output)
  - exports png masks:
    - truth / before / after
    - before_error / after_error
    - corrected / unresolved / failure_map
  - exports summary json:
    - pre/post error bits
    - corrected/unresolved bits
    - decoded_success
    - executed_iters/stopped_early/stop_reason
- Added demo script:
  - `scripts/demo_ibdd_visualize.py`
  - configurable: `--output-dir`, `--seed`, `--flip-count`, `--prefix`, `--scale`
  - prints key output paths and decode success/failure summary
- Added tests:
  - `tests/test_ibdd_visualization.py`
  - `tests/test_demo_ibdd_visualize_smoke.py`
- Updated docs:
  - `README.md` add iBDD visualization contract and run command
  - `README_CN.md` add Chinese usage and output explanation

Verification:
- `python -m pytest tests/test_ibdd_visualization.py tests/test_demo_ibdd_visualize_smoke.py -q` -> `3 passed`
- `python -m pytest -q` -> `80 passed, 1 warning`

## 2026-02-26 - Batch failed-sample mining + batch visualization
- Implemented batch failed-sample mining (iBDD-only) with configurable SNR:
  - `src/ofec_research/mining/batch_failed.py`
  - exports only failed frames (`post_error_bits >= min_post_error_bits`)
  - outputs:
    - `sample_*.npz`
    - `failed_samples_index.csv`
    - `failed_samples_summary.json`
- Added truth-bit export for sample-level comparison:
  - updated `src/ofec_research/mining/pipeline.py`
  - `sample_*.npz` now includes `truth_bits`
- Implemented batch visualization for mined NPZ samples:
  - `src/ofec_research/visualization/mining_batch.py`
  - generates per-sample images and summaries:
    - truth/before/after + before_error/after_error + corrected/unresolved
  - outputs:
    - `visualization_index.csv`
    - `visualization_summary.json`
- Added scripts:
  - `scripts/demo_mining_failed_batch.py`
  - `scripts/demo_mining_visualize_batch.py`
- Added tests:
  - `tests/test_failed_mining_batch.py`
  - `tests/test_mining_batch_visualize.py`
  - `tests/test_demo_failed_mining_and_visualize_smoke.py`

Verification:
- `python -m pytest tests/test_failed_mining_batch.py tests/test_mining_batch_visualize.py tests/test_demo_failed_mining_and_visualize_smoke.py -q` -> `3 passed`
- `python -m pytest tests/test_mining_pipeline.py tests/test_cnn_data.py -q` -> `9 passed`
- `python -m pytest -q` -> `83 passed, 1 warning`

## 2026-02-26 - Repository slimming and tracking cleanup
- Added `.gitignore` to stop tracking generated/runtime files:
  - `artifacts/`
  - `__pycache__/`, `*.pyc`
  - `*.egg-info/`
  - `.vscode/`
- Removed generated files from Git index (kept local files on disk):
  - runtime artifacts under `artifacts/`
  - python caches and compiled files
  - editable install metadata under `src/ofec_research.egg-info/`
  - local editor file `.vscode/settings.json`
- Goal: keep repository history focused on source/config/docs/tests only; generated outputs remain reproducible via demo scripts.

## 2026-02-27 - Architecture readability doc + Chinese comments on main chain
- Added a detailed Chinese architecture document:
  - `docs/PROJECT_ARCHITECTURE_CN.md`
  - includes folder-by-folder and file-by-file purpose mapping for:
    - root/configs/docs/scripts/src/tests
    - main reading order for the OFEC->16QAM->AWGN->demod->iBDD chain
- Added Chinese readability comments to the main no-CNN chain code without changing behavior:
  - `src/ofec_research/eval/no_spr.py`
  - `src/ofec_research/ofec/encoder.py`
  - `src/ofec_research/ibdd/runner.py`
  - `scripts/demo_no_spr_eval.py`
- Updated README navigation:
  - linked `docs/PROJECT_ARCHITECTURE_CN.md` in layout/run sections.

Verification:
- `python -m pytest -q` -> `83 passed, 1 warning`

## 2026-02-27 - Mainline function-level reading map document
- Added one-page code reading map document:
  - `docs/MAINLINE_CODE_READING_MAP_CN.md`
- Document scope:
  - function-level call chain from `scripts/demo_no_spr_eval.py` to `ComponentCode.bdd_decode()`
  - call graph (Mermaid), loop nesting, per-frame decode call count, data shapes, and breakpoint suggestions
- Updated README navigation links:
  - `docs/MAINLINE_CODE_READING_MAP_CN.md`
