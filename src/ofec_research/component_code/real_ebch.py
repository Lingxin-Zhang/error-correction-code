from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .base import BDDStatus, ComponentCode


@dataclass(frozen=True)
class _GF256Tables:
    exp: NDArray[np.uint8]
    log: NDArray[np.int16]


class RealEBCH256239Adapter(ComponentCode):
    """
    Internal eBCH-like (256,239) implementation for the OIF-800ZR research path.

    Implementation notes:
    - Binary code length `n=256`, info length `k=239`, parity bits `r=17`.
    - Core body is a GF(2^8)-based double-error-correcting code on 255 bits.
    - The 256th bit is an extension parity bit.
    - BDD attempts up to 2 corrections in the 255-bit body + optional extension parity correction.

    TODO(standard-gap): replace this internal construction with the exact
    OIF-800ZR normative eBCH polynomial/shortening definition once locked.
    TODO(research-simplification): this implementation targets deterministic
    bounded-distance behavior and API compatibility, but does not yet claim
    bit-exact standards conformance.
    """

    n = 256
    k = 239
    r = n - k
    body_n = 255
    body_r = 16
    body_k = body_n - body_r
    primitive_poly = 0x11D

    def __init__(self, *, device: str = "cpu", dtype: str = "uint8") -> None:
        self.device = device
        self.dtype = dtype
        self._gf = self._build_gf256_tables()
        self._alpha_pow = self._gf.exp[:255].astype(np.uint8)
        self._log = self._gf.log
        self._h_body = self._build_body_h_matrix()
        self._info_positions, self._parity_positions, self._h_p_inv, self._h_i = (
            self._build_systematic_partition(self._h_body)
        )

    @staticmethod
    def is_dependency_available() -> bool:
        # Internal implementation path is always available.
        return True

    def encode(self, info_bits: NDArray[np.uint8]) -> NDArray[np.uint8]:
        bits = np.asarray(info_bits, dtype=np.uint8)
        if bits.ndim != 1 or bits.shape[0] != self.k:
            raise ValueError(f"info_bits must be 1-D uint8 array of length {self.k}")
        if np.any((bits != 0) & (bits != 1)):
            raise ValueError("info_bits must be binary (0/1)")

        body_info = bits.copy()  # 239 bits
        body_synd = (self._h_i @ body_info) & 1
        body_parity = (self._h_p_inv @ body_synd) & 1

        body_codeword = np.zeros(self.body_n, dtype=np.uint8)
        body_codeword[self._info_positions] = body_info
        body_codeword[self._parity_positions] = body_parity

        ext_parity = np.uint8(np.sum(body_codeword) & 1)
        return np.concatenate([body_codeword, np.array([ext_parity], dtype=np.uint8)])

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

        body = rx[: self.body_n].copy()
        ext = int(rx[self.body_n])
        s1, s3 = self._compute_syndromes(body)
        error_positions: list[int] = []
        meta: dict[str, Any] = {
            "decoder_impl": "real_ebch_internal_oif_path",
            "s1": int(s1),
            "s3": int(s3),
            "corrected_error_count": 0,
            "body_error_count": 0,
            "ext_error_corrected": False,
        }

        body_candidate = body.copy()
        body_locs, fail_reason = self._decode_body_error_positions(s1, s3)
        if fail_reason is not None:
            meta["failure_reason"] = fail_reason
            return body[self._info_positions].copy(), BDDStatus.DECODE_FAILURE, [], meta

        for loc in body_locs:
            body_candidate[loc] ^= 1
        error_positions.extend(body_locs)

        parity_expected = int(np.sum(body_candidate) & 1)
        ext_candidate = ext
        if parity_expected != ext_candidate:
            ext_candidate ^= 1
            error_positions.append(self.body_n)
            meta["ext_error_corrected"] = True

        post_s1, post_s3 = self._compute_syndromes(body_candidate)
        post_parity_expected = int(np.sum(body_candidate) & 1)
        valid = (post_s1 == 0) and (post_s3 == 0) and (post_parity_expected == ext_candidate)
        if not valid:
            meta["failure_reason"] = "post_correction_validation_failed"
            return body[self._info_positions].copy(), BDDStatus.DECODE_FAILURE, [], meta

        meta["corrected_error_count"] = len(error_positions)
        meta["body_error_count"] = len(body_locs)
        if len(error_positions) == 0:
            status = BDDStatus.VALID_CODEWORD
        else:
            status = BDDStatus.CORRECTED

        decoded_info = body_candidate[self._info_positions].copy()
        return decoded_info, status, [int(x) for x in error_positions], meta

    def _decode_body_error_positions(
        self, s1: int, s3: int
    ) -> tuple[list[int], str | None]:
        if s1 == 0 and s3 == 0:
            return [], None

        if s1 != 0 and s3 == self._gf_pow(s1, 3):
            loc = int(self._log[s1])
            if loc < 0:
                return [], "single_error_log_lookup_failed"
            return [loc], None

        if s1 == 0 and s3 != 0:
            return [], "invalid_syndrome_s1_zero_s3_nonzero"

        num = s3 ^ self._gf_pow(s1, 3)
        sigma2 = self._gf_div(num, s1)
        roots = self._find_roots_for_locator(s1, sigma2)
        roots = sorted(set(roots))
        if len(roots) != 2:
            return [], "locator_roots_not_two_distinct"
        locs: list[int] = []
        for root in roots:
            if root == 0:
                return [], "locator_root_zero_invalid_for_255_body"
            loc = int(self._log[root])
            if loc < 0:
                return [], "locator_log_lookup_failed"
            locs.append(loc)
        if locs[0] == locs[1]:
            return [], "duplicate_locator_positions"
        return sorted(locs), None

    def _find_roots_for_locator(self, sigma1: int, sigma2: int) -> list[int]:
        roots: list[int] = []
        for x in range(1, 256):
            v = self._gf_pow(x, 2) ^ self._gf_mul(sigma1, x) ^ sigma2
            if v == 0:
                roots.append(x)
        return roots

    def _compute_syndromes(self, body_bits: NDArray[np.uint8]) -> tuple[int, int]:
        idx = np.flatnonzero(body_bits).astype(np.int64)
        s1 = 0
        s3 = 0
        for i in idx:
            pos = int(i % 255)
            s1 ^= int(self._alpha_pow[pos])
            s3 ^= int(self._alpha_pow[(3 * pos) % 255])
        return s1, s3

    @classmethod
    def _build_gf256_tables(cls) -> _GF256Tables:
        exp = np.zeros(512, dtype=np.uint16)
        log = np.full(256, -1, dtype=np.int16)
        x = 1
        for i in range(255):
            exp[i] = x
            log[x] = i
            x <<= 1
            if x & 0x100:
                x ^= cls.primitive_poly
        for i in range(255, 512):
            exp[i] = exp[i - 255]
        return _GF256Tables(exp=exp.astype(np.uint8), log=log)

    @staticmethod
    def _byte_to_bits_le(x: int) -> NDArray[np.uint8]:
        return np.array([(x >> i) & 1 for i in range(8)], dtype=np.uint8)

    def _build_body_h_matrix(self) -> NDArray[np.uint8]:
        h = np.zeros((self.body_r, self.body_n), dtype=np.uint8)
        for j in range(self.body_n):
            a1 = int(self._alpha_pow[j % 255])
            a3 = int(self._alpha_pow[(3 * j) % 255])
            h[:8, j] = self._byte_to_bits_le(a1)
            h[8:, j] = self._byte_to_bits_le(a3)
        return h

    def _build_systematic_partition(
        self, h: NDArray[np.uint8]
    ) -> tuple[list[int], list[int], NDArray[np.uint8], NDArray[np.uint8]]:
        preferred_parity = list(range(239, 255))
        h_p = h[:, preferred_parity]
        if self._gf2_rank(h_p) == self.body_r:
            parity_positions = preferred_parity
        else:
            parity_positions = self._pick_independent_columns(h, need=self.body_r)
        info_positions = [i for i in range(self.body_n) if i not in set(parity_positions)]
        if len(info_positions) != self.body_k:
            raise RuntimeError(
                f"internal partition failed: info={len(info_positions)}, expected={self.body_k}"
            )
        h_p = h[:, parity_positions]
        h_i = h[:, info_positions]
        h_p_inv = self._gf2_inv(h_p)
        return info_positions, parity_positions, h_p_inv, h_i

    @staticmethod
    def _pick_independent_columns(h: NDArray[np.uint8], need: int) -> list[int]:
        selected: list[int] = []
        cur = np.zeros((h.shape[0], 0), dtype=np.uint8)
        for col in range(h.shape[1]):
            candidate = np.concatenate([cur, h[:, [col]]], axis=1)
            if RealEBCH256239Adapter._gf2_rank(candidate) > RealEBCH256239Adapter._gf2_rank(cur):
                selected.append(col)
                cur = candidate
                if len(selected) == need:
                    return selected
        raise RuntimeError("failed to pick independent columns for parity partition")

    @staticmethod
    def _gf2_rank(a: NDArray[np.uint8]) -> int:
        m = a.copy().astype(np.uint8)
        rows, cols = m.shape
        r = 0
        for c in range(cols):
            pivot = None
            for rr in range(r, rows):
                if m[rr, c] == 1:
                    pivot = rr
                    break
            if pivot is None:
                continue
            if pivot != r:
                m[[r, pivot]] = m[[pivot, r]]
            for rr in range(rows):
                if rr != r and m[rr, c] == 1:
                    m[rr, :] ^= m[r, :]
            r += 1
            if r == rows:
                break
        return r

    @staticmethod
    def _gf2_inv(a: NDArray[np.uint8]) -> NDArray[np.uint8]:
        n = a.shape[0]
        if a.shape[0] != a.shape[1]:
            raise ValueError("matrix to invert must be square")
        left = a.copy().astype(np.uint8)
        right = np.eye(n, dtype=np.uint8)
        for c in range(n):
            pivot = None
            for r in range(c, n):
                if left[r, c] == 1:
                    pivot = r
                    break
            if pivot is None:
                raise ValueError("matrix is singular over GF(2)")
            if pivot != c:
                left[[c, pivot]] = left[[pivot, c]]
                right[[c, pivot]] = right[[pivot, c]]
            for r in range(n):
                if r != c and left[r, c] == 1:
                    left[r, :] ^= left[c, :]
                    right[r, :] ^= right[c, :]
        return right

    def _gf_mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return int(self._gf.exp[int(self._log[a]) + int(self._log[b])])

    def _gf_div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("GF(256) division by zero")
        if a == 0:
            return 0
        return int(self._gf.exp[(int(self._log[a]) - int(self._log[b])) % 255])

    def _gf_pow(self, a: int, p: int) -> int:
        if p < 0:
            raise ValueError("negative powers are not supported")
        if a == 0:
            return 0 if p > 0 else 1
        return int(self._gf.exp[(int(self._log[a]) * p) % 255])
