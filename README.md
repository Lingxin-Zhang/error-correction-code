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

## Directory Layout
- `src/ofec_research/`: core code
- `tests/`: unit tests
- `configs/`: experiment configs
- `scripts/`: helper scripts
- `docs/`: design/spec notes
- `artifacts/`: generated outputs

## Run
1. Install deps (after activating a new conda env): `pip install -e .[dev]`
2. Check env: `python scripts/check_env.py`
3. Run tests: `python -m pytest -q`
4. Dry-run: `python -m ofec_research.cli --config configs/default.yaml --dry-run`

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

## TODO (Tracked Research Gaps)
- [ ] TODO(standard-gap): replace placeholder adapter with real `eBCH(256,239)` backend
- [ ] Implement OFEC topology with `B=16`, `N=128`
- [ ] Implement HD-only iBDD loop with per-iteration status stats
- [ ] Add residual/stall-pattern sample mining mode
- [ ] Add CNN v1 training/inference closure
- [ ] Add end-to-end baseline trend reproduction (No SPR)

## References (User-Provided)
- `7_编织码_2024_800G_OIF-800ZR-01.0.pdf`
- `Open ROADM标准OFEC码在300 Gbit_s FPGA系统中的验证.pdf`
- `OpenROADM_MSA 6.0 W-Port Digital Specification_Rev_1.0.1 (1).pdf`
- `讲eBCH解码_可惜只讲乘积码没讲编织码_1610.06050v2.pdf`
- `组会10-oFEC编码和解码.md`
