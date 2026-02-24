# OFEC Research Spec (Phase-1)

## 1. Purpose
This document defines the phase-1 research contract for the OFEC project.
It is the source of truth for scope boundary, terminology, and TODO tagging.

## 2. Hard Constraints
- Language/framework: Python + PyTorch.
- OFEC in this project is a research version first.
- Component code target: `eBCH(256,239)` via adapter layer.
- Fixed OFEC params in phase-1: `B=16`, `N=128`.
- Each OFEC bit is protected by two component codewords.
- Decoder in phase-1: `HD-only iBDD` only.
- BDD output states are mandatory:
  - `valid_codeword`
  - `corrected`
  - `decode_failure`

## 3. Simulation Contract
- Primary x-axis: `snr_db`.
- Also support `esn0_db` with conversion utility and config option.
- Minimum reported metrics:
  - `pre_fec_ber`
  - `post_fec_ber`
- Result file schema must include:
  - `decoder_type`, `iter_num`, `snr_db`, `esn0_db`.

## 4. Sample Mining Contract
- Must provide a dedicated sample-mining mode.
- Lower SNR is allowed to increase residual/stall sample yield.
- Saved sample metadata must include:
  - `snr_db`
  - `iter_num`
  - `frame_id`
  - `error_count`
  - optional extra fields as needed.

## 5. CNN v1 Contract
- Input:
  - hard-bit map after iBDD
  - recommended: failure-flag map
  - optional: `rx_hard_bits`
- Output:
  - binary `error_mask`
- Inference compose rule:
  - `final_bits = ibdd_out_bits XOR predicted_mask`

## 6. TODO Policy
Any unimplemented standards detail must be explicitly marked as:
- `TODO(standard-gap): <what is missing>`
- `TODO(research-simplification): <what is simplified now>`

No silent simplification is allowed.

## 7. Document Update Policy
- After each subtask:
  - update `README.md`
  - append `PROJECT_LOG.md`
- Update `memory.md` only when long-term rules change.
