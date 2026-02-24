from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .base import BDDStatus, ComponentCode


class PlaceholderEBCH256239Adapter(ComponentCode):
    """
    Research placeholder for eBCH(256,239) component code adapter.

    TODO(standard-gap): Replace this placeholder linear code with a real
    eBCH(256,239) encoder/Bdd decoder adapter backed by a verified BCH/eBCH
    implementation.
    """

    n = 256
    k = 239
    parity_bits = n - k

    def __init__(self) -> None:
        self._a = self._build_systematic_a(self.parity_bits, self.k)
        self._syndrome_to_location = self._build_syndrome_lut(self._a)

    def encode(self, info_bits: NDArray[np.uint8]) -> NDArray[np.uint8]:
        bits = np.asarray(info_bits, dtype=np.uint8)
        if bits.ndim != 1 or bits.shape[0] != self.k:
            raise ValueError(f"info_bits must be 1-D uint8 array of length {self.k}")
        if np.any((bits != 0) & (bits != 1)):
            raise ValueError("info_bits must be binary (0/1)")
        parity = (self._a @ bits) & 1
        return np.concatenate([bits, parity.astype(np.uint8)])

    def bdd_decode(
        self, codeword_bits_hard: NDArray[np.uint8]
    ) -> tuple[NDArray[np.uint8], BDDStatus, list[int], dict[str, Any]]:
        rx = np.asarray(codeword_bits_hard, dtype=np.uint8).copy()
        if rx.ndim != 1 or rx.shape[0] != self.n:
            raise ValueError(
                f"codeword_bits_hard must be 1-D uint8 array of length {self.n}"
            )
        if np.any((rx != 0) & (rx != 1)):
            raise ValueError("codeword_bits_hard must be binary (0/1)")

        syndrome = self._compute_syndrome(rx)
        syn_key = self._syndrome_to_int(syndrome)
        syn_weight = int(np.sum(syndrome))
        meta: dict[str, Any] = {
            "decoder_impl": "research_linear_placeholder",
            "syndrome_weight": syn_weight,
            "corrected_error_count": 0,
        }

        if syn_key == 0:
            return rx[: self.k], BDDStatus.VALID_CODEWORD, [], meta

        loc = self._syndrome_to_location.get(syn_key)
        if loc is None:
            meta["failure_reason"] = "syndrome_not_in_single_error_lut"
            return rx[: self.k], BDDStatus.DECODE_FAILURE, [], meta

        rx[loc] ^= 1
        post = self._compute_syndrome(rx)
        if self._syndrome_to_int(post) != 0:
            meta["failure_reason"] = "post_correction_nonzero_syndrome"
            return rx[: self.k], BDDStatus.DECODE_FAILURE, [], meta

        meta["corrected_error_count"] = 1
        return rx[: self.k], BDDStatus.CORRECTED, [int(loc)], meta

    @staticmethod
    def _build_systematic_a(rows: int, cols: int) -> NDArray[np.uint8]:
        # Columns are unique non-zero parity vectors, excluding identity vectors.
        vectors: list[int] = []
        used: set[int] = set()
        identity = {1 << i for i in range(rows)}
        v = 1
        max_v = (1 << rows) - 1
        while len(vectors) < cols and v <= max_v:
            if v not in used and v not in identity:
                vectors.append(v)
                used.add(v)
            v += 1
        if len(vectors) < cols:
            raise RuntimeError("Not enough unique syndrome vectors for placeholder code")

        out = np.zeros((rows, cols), dtype=np.uint8)
        for c, val in enumerate(vectors):
            for r in range(rows):
                out[r, c] = (val >> r) & 1
        return out

    @classmethod
    def _build_syndrome_lut(cls, a: NDArray[np.uint8]) -> dict[int, int]:
        rows, cols = a.shape
        lut: dict[int, int] = {}
        for idx in range(cols):
            key = cls._syndrome_to_int(a[:, idx])
            lut[key] = idx
        for r in range(rows):
            key = 1 << r
            lut[key] = cols + r
        return lut

    def _compute_syndrome(self, rx: NDArray[np.uint8]) -> NDArray[np.uint8]:
        info = rx[: self.k]
        parity = rx[self.k :]
        return ((self._a @ info) ^ parity) & 1

    @staticmethod
    def _syndrome_to_int(s: NDArray[np.uint8]) -> int:
        key = 0
        for i, b in enumerate(s):
            key |= (int(b) & 1) << i
        return key

