from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ofec_research.component_code import BDDStatus, ComponentCode
from ofec_research.ofec import OFECEncodedBlock

# HD-only iBDD 研究版主循环：
# 每轮依次执行 row pass 和 col pass，并统计 BDD 三状态。

@dataclass(frozen=True)
class IBDDConfig:
    iter_num: int
    seed: int
    decoder_type: str
    device: str = "cpu"
    dtype: str = "uint8"
    early_stop_no_correction: bool = True


@dataclass(frozen=True)
class IBDDResult:
    hard_bits_before: NDArray[np.uint8]
    hard_bits_after: NDArray[np.uint8]
    per_iter_status_stats: list[dict[str, Any]]
    total_status_stats: dict[str, dict[str, int]]
    failure_map: NDArray[np.uint8]
    executed_iters: int
    stopped_early: bool
    stop_reason: str | None
    meta: dict[str, Any]


class IBDDRunner:
    def __init__(self, component_code: ComponentCode, mapping_B: int, mapping_N: int) -> None:
        self.component_code = component_code
        self.B = mapping_B
        self.N = mapping_N
        if self.component_code.k < max(self.B, self.N):
            raise ValueError(
                f"component_code.k={self.component_code.k} must be >= max(B, N)={max(self.B, self.N)}"
            )

    @staticmethod
    def _zero_status_counts() -> dict[str, int]:
        return {
            BDDStatus.VALID_CODEWORD.value: 0,
            BDDStatus.CORRECTED.value: 0,
            BDDStatus.DECODE_FAILURE.value: 0,
        }

    def run(
        self,
        encoded_block: OFECEncodedBlock,
        config: IBDDConfig,
        initial_hard_bits: NDArray[np.uint8] | None = None,
    ) -> IBDDResult:
        if config.iter_num <= 0:
            raise ValueError("iter_num must be > 0")

        _ = np.random.default_rng(config.seed)

        if initial_hard_bits is None:
            # 未显式传入信道硬判决时，默认从编码端信息平面开始（调试用途）。
            hard = np.asarray(encoded_block.info_bits_matrix, dtype=np.uint8).copy()
        else:
            hard = np.asarray(initial_hard_bits, dtype=np.uint8).copy()

        if hard.shape != (self.B, self.N):
            raise ValueError(
                f"initial hard bits shape must be ({self.B}, {self.N}), got {hard.shape}"
            )
        if np.any((hard != 0) & (hard != 1)):
            raise ValueError("initial hard bits must be binary (0/1)")

        hard_before = hard.copy()
        failure_map = np.zeros((self.B, self.N), dtype=np.uint8)
        per_iter_status_stats: list[dict[str, Any]] = []

        total_row = self._zero_status_counts()
        total_col = self._zero_status_counts()

        stopped_early = False
        stop_reason: str | None = None

        for iter_idx in range(config.iter_num):
            # 保存本轮输入，用于后续 bit 变化统计。
            iter_input = hard.copy()
            row_stats = self._zero_status_counts()
            col_stats = self._zero_status_counts()
            corrected_in_iter = 0

            # row pass：逐行组件码译码并回写。
            for r in range(self.B):
                cw = encoded_block.row_codewords[r].copy()
                cw[: self.N] = hard[r, :]
                decoded, status, _, _ = self.component_code.bdd_decode(cw)
                key = status.value
                row_stats[key] += 1
                total_row[key] += 1
                if status == BDDStatus.CORRECTED:
                    corrected_in_iter += 1
                elif status == BDDStatus.DECODE_FAILURE:
                    # 研究版 failure_map 为粗粒度：行失败则整行置 1。
                    failure_map[r, :] = 1
                hard[r, :] = decoded[: self.N]

            # col pass：逐列组件码译码并回写。
            for c in range(self.N):
                cw = encoded_block.col_codewords[c].copy()
                cw[: self.B] = hard[:, c]
                decoded, status, _, _ = self.component_code.bdd_decode(cw)
                key = status.value
                col_stats[key] += 1
                total_col[key] += 1
                if status == BDDStatus.CORRECTED:
                    corrected_in_iter += 1
                elif status == BDDStatus.DECODE_FAILURE:
                    # 研究版 failure_map 为粗粒度：列失败则整列置 1。
                    failure_map[:, c] = 1
                hard[:, c] = decoded[: self.B]

            # 记录本轮 bit 翻转摘要，供后续 mining/stall 分析使用。
            diff = iter_input ^ hard
            changed_bits = int(np.sum(diff))
            one_to_zero = int(np.sum((iter_input == 1) & (hard == 0)))
            zero_to_one = int(np.sum((iter_input == 0) & (hard == 1)))

            per_iter_status_stats.append(
                {
                    "iter_idx": iter_idx + 1,
                    "row": dict(row_stats),
                    "col": dict(col_stats),
                    "corrected_total": corrected_in_iter,
                    "bit_change_summary": {
                        "changed_bits": changed_bits,
                        "one_to_zero": one_to_zero,
                        "zero_to_one": zero_to_one,
                    },
                }
            )

            if config.early_stop_no_correction and corrected_in_iter == 0:
                # 早停：整轮没有 corrected，则提前结束。
                stopped_early = True
                stop_reason = "no_correction_in_iteration"
                break

        # 汇总 row/col 两方向的状态计数。
        total_overall = {
            k: total_row[k] + total_col[k] for k in self._zero_status_counts().keys()
        }

        # TODO(research-simplification): this result uses a coarse failure_map that marks
        # full row/column slices on decode_failure; fine-grained per-bit failure semantics
        # will be refined in the residual/stall mining task.
        # TODO(standard-gap): align iBDD schedule/update policy and failure semantics with
        # standards-aligned OFEC component-code mapping details.
        return IBDDResult(
            hard_bits_before=hard_before,
            hard_bits_after=hard,
            per_iter_status_stats=per_iter_status_stats,
            total_status_stats={
                "row": total_row,
                "col": total_col,
                "overall": total_overall,
            },
            failure_map=failure_map,
            executed_iters=len(per_iter_status_stats),
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            meta={
                "iter_num": config.iter_num,
                "seed": config.seed,
                "decoder_type": config.decoder_type,
                "device": config.device,
                "dtype": config.dtype,
            },
        )
