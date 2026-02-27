from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ofec_research.component_code import ComponentCode


@dataclass(frozen=True)
class OFECConfig:
    component_n: int | None = None
    component_k: int | None = None
    component_t: int | None = None
    B: int = 16
    N: int = 128
    standard_profile: str = "oif_800zr"
    seed: int = 42
    dtype: str = "uint8"
    device: str = "cpu"


@dataclass(frozen=True)
class ComponentRef:
    axis: str
    component_id: int
    bit_pos: int


@dataclass(frozen=True)
class OIFCoord:
    R: int
    C: int
    r: int
    c: int


@dataclass(frozen=True)
class OFECMapping:
    B: int
    N: int
    bit_to_components: dict[int, tuple[ComponentRef, ComponentRef]]
    component_to_bits: dict[tuple[str, int], list[int]]
    bit_to_oif_coord: dict[int, OIFCoord]


@dataclass(frozen=True)
class CoverageReport:
    ok: bool
    total_bits: int
    bad_bit_ids: list[int]
    details: list[str]
    coverage_count: dict[int, int]


@dataclass(frozen=True)
class OIFClauseMappingReport:
    ok: bool
    total_bits: int
    total_stream_bits: int
    bad_bit_ids: list[int]
    bad_indices: list[int]
    details: list[str]


@dataclass(frozen=True)
class OFECEncodedBlock:
    info_bits_matrix: NDArray[np.uint8]
    row_codewords: NDArray[np.uint8]
    col_codewords: NDArray[np.uint8]
    flattened_bits: NDArray[np.uint8]


def _bit_id_from_oif_coord(B: int, N: int, coord: OIFCoord) -> int:
    if coord.R < 0 or coord.R >= B:
        raise ValueError(f"OIF coord R out of range [0,{B - 1}]: {coord.R}")
    if coord.C < 0 or coord.C >= N:
        raise ValueError(f"OIF coord C out of range [0,{N - 1}]: {coord.C}")
    if coord.r != coord.C:
        raise ValueError(f"OIF coord r must match C in phase-1 profile: r={coord.r}, C={coord.C}")
    if coord.c != coord.R:
        raise ValueError(f"OIF coord c must match R in phase-1 profile: c={coord.c}, R={coord.R}")
    return coord.R * N + coord.C


def _flattened_index_from_component_ref(
    *,
    B: int,
    N: int,
    component_n: int,
    ref: ComponentRef,
) -> int:
    if ref.bit_pos < 0 or ref.bit_pos >= component_n:
        raise ValueError(
            f"component bit_pos out of range [0,{component_n - 1}] for {ref.axis}[{ref.component_id}]"
        )
    if ref.axis == "row":
        if ref.component_id < 0 or ref.component_id >= B:
            raise ValueError(f"row component_id out of range [0,{B - 1}]: {ref.component_id}")
        return ref.component_id * component_n + ref.bit_pos
    if ref.axis == "col":
        if ref.component_id < 0 or ref.component_id >= N:
            raise ValueError(f"col component_id out of range [0,{N - 1}]: {ref.component_id}")
        return (B * component_n) + (ref.component_id * component_n) + ref.bit_pos
    raise ValueError(f"unknown component axis: {ref.axis}")


def _component_ref_from_flattened_index(
    *,
    B: int,
    N: int,
    component_n: int,
    flat_idx: int,
) -> ComponentRef:
    total = (B + N) * component_n
    if flat_idx < 0 or flat_idx >= total:
        raise ValueError(f"flat_idx out of range [0,{total - 1}]: {flat_idx}")
    row_span = B * component_n
    if flat_idx < row_span:
        cid = flat_idx // component_n
        bit_pos = flat_idx % component_n
        return ComponentRef(axis="row", component_id=int(cid), bit_pos=int(bit_pos))
    local = flat_idx - row_span
    cid = local // component_n
    bit_pos = local % component_n
    return ComponentRef(axis="col", component_id=int(cid), bit_pos=int(bit_pos))


def _build_mapping(B: int, N: int) -> OFECMapping:
    bit_to_components: dict[int, tuple[ComponentRef, ComponentRef]] = {}
    component_to_bits: dict[tuple[str, int], list[int]] = {}
    bit_to_oif_coord: dict[int, OIFCoord] = {}
    for r in range(B):
        component_to_bits[("row", r)] = []
    for c in range(N):
        component_to_bits[("col", c)] = []

    for r in range(B):
        for c in range(N):
            bit_id = r * N + c
            # 每个 bit 同时映射到一个行码字位置和一个列码字位置（双重保护）。
            row_ref = ComponentRef(axis="row", component_id=r, bit_pos=c)
            col_ref = ComponentRef(axis="col", component_id=c, bit_pos=r)
            bit_to_components[bit_id] = (row_ref, col_ref)
            # OIF-style symbolic coordinate tuple for tracking mapping semantics:
            # R/C: row and column component-code ids
            # r/c: in-codeword bit positions in row and column directions
            bit_to_oif_coord[bit_id] = OIFCoord(R=r, C=c, r=c, c=r)
            component_to_bits[("row", r)].append(bit_id)
            component_to_bits[("col", c)].append(bit_id)

    return OFECMapping(
        B=B,
        N=N,
        bit_to_components=bit_to_components,
        component_to_bits=component_to_bits,
        bit_to_oif_coord=bit_to_oif_coord,
    )


def validate_oif_clause_mapping_and_output_order(
    *,
    mapping: OFECMapping,
    encoded_block: OFECEncodedBlock,
    component_n: int,
) -> OIFClauseMappingReport:
    total_bits = mapping.B * mapping.N
    total_stream_bits = (mapping.B + mapping.N) * component_n
    bad_bit_ids: list[int] = []
    bad_indices: list[int] = []
    details: list[str] = []

    if encoded_block.flattened_bits.size != total_stream_bits:
        details.append(
            "flattened_bits size mismatch: "
            f"expected={total_stream_bits}, got={encoded_block.flattened_bits.size}"
        )
        bad_indices.append(-1)

    # gate-1：bit_id <-> OIF{R,C,r,c} 互逆一致性检查
    for bit_id in range(total_bits):
        coord = mapping.bit_to_oif_coord.get(bit_id)
        refs = mapping.bit_to_components.get(bit_id)
        if coord is None or refs is None:
            bad_bit_ids.append(bit_id)
            details.append(f"bit_id={bit_id}: missing coord or refs")
            continue
        try:
            inv = _bit_id_from_oif_coord(mapping.B, mapping.N, coord)
        except ValueError as exc:
            bad_bit_ids.append(bit_id)
            details.append(f"bit_id={bit_id}: invalid OIF coord: {exc}")
            continue
        if inv != bit_id:
            bad_bit_ids.append(bit_id)
            details.append(
                f"bit_id={bit_id}: OIF inverse mismatch, inverse={inv}, coord={coord}"
            )
        row_ref, col_ref = refs
        if row_ref.axis != "row" or col_ref.axis != "col":
            bad_bit_ids.append(bit_id)
            details.append(f"bit_id={bit_id}: axis ordering mismatch for refs")
            continue
        if row_ref.component_id != coord.R or row_ref.bit_pos != coord.r:
            bad_bit_ids.append(bit_id)
            details.append(
                f"bit_id={bit_id}: row ref mismatch row_ref={row_ref} coord={coord}"
            )
        if col_ref.component_id != coord.C or col_ref.bit_pos != coord.c:
            bad_bit_ids.append(bit_id)
            details.append(
                f"bit_id={bit_id}: col ref mismatch col_ref={col_ref} coord={coord}"
            )

    # gate-2：flattened 输出顺序与 component ref 的索引转换一致性检查
    max_check = min(int(encoded_block.flattened_bits.size), total_stream_bits)
    for flat_idx in range(max_check):
        try:
            ref = _component_ref_from_flattened_index(
                B=mapping.B, N=mapping.N, component_n=component_n, flat_idx=flat_idx
            )
            inv_flat = _flattened_index_from_component_ref(
                B=mapping.B, N=mapping.N, component_n=component_n, ref=ref
            )
        except ValueError as exc:
            bad_indices.append(flat_idx)
            details.append(f"flat_idx={flat_idx}: index conversion error: {exc}")
            continue
        if inv_flat != flat_idx:
            bad_indices.append(flat_idx)
            details.append(
                f"flat_idx={flat_idx}: round-trip mismatch, inv_flat={inv_flat}, ref={ref}"
            )
            continue

        if ref.axis == "row":
            expected = int(encoded_block.row_codewords[ref.component_id, ref.bit_pos])
        else:
            expected = int(encoded_block.col_codewords[ref.component_id, ref.bit_pos])
        actual = int(encoded_block.flattened_bits[flat_idx])
        if actual != expected:
            bad_indices.append(flat_idx)
            details.append(
                f"flat_idx={flat_idx}: output-order mismatch, ref={ref}, expected={expected}, actual={actual}"
            )

    return OIFClauseMappingReport(
        ok=(len(bad_bit_ids) == 0 and len(bad_indices) == 0),
        total_bits=total_bits,
        total_stream_bits=total_stream_bits,
        bad_bit_ids=sorted(set(bad_bit_ids)),
        bad_indices=sorted(set(bad_indices)),
        details=details,
    )


def validate_double_coverage(mapping: OFECMapping) -> CoverageReport:
    total_bits = mapping.B * mapping.N
    bad_bit_ids: list[int] = []
    details: list[str] = []
    coverage_count: dict[int, int] = {bit_id: 0 for bit_id in range(total_bits)}

    # 检查每个 bit 至少有且仅有两个保护引用。
    for bit_id in range(total_bits):
        refs = mapping.bit_to_components.get(bit_id)
        if refs is None or len(refs) != 2:
            bad_bit_ids.append(bit_id)
            details.append(f"bit_id={bit_id}: missing two component refs")
            continue
        a, b = refs
        if a.axis == b.axis and a.component_id == b.component_id:
            bad_bit_ids.append(bit_id)
            details.append(
                f"bit_id={bit_id}: duplicate protection ref {a.axis}:{a.component_id}"
            )

    # 统计每个 bit 被 component_to_bits 覆盖次数，目标必须为 2。
    for bit_ids in mapping.component_to_bits.values():
        for bit_id in bit_ids:
            coverage_count[bit_id] = coverage_count.get(bit_id, 0) + 1

    for comp_key, bit_ids in mapping.component_to_bits.items():
        for bit_id in bit_ids:
            refs = mapping.bit_to_components.get(bit_id)
            if refs is None:
                bad_bit_ids.append(bit_id)
                details.append(f"component={comp_key}: bit_id={bit_id} missing reverse map")
                continue
            covered = any((ref.axis, ref.component_id) == comp_key for ref in refs)
            if not covered:
                bad_bit_ids.append(bit_id)
                details.append(
                    f"component={comp_key}: bit_id={bit_id} reverse map not aligned"
                )

    for bit_id in range(total_bits):
        if coverage_count.get(bit_id, 0) != 2:
            bad_bit_ids.append(bit_id)
            details.append(
                f"bit_id={bit_id}: expected coverage count == 2, got {coverage_count.get(bit_id, 0)}"
            )

    for bit_id in range(total_bits):
        coord = mapping.bit_to_oif_coord.get(bit_id)
        refs = mapping.bit_to_components.get(bit_id)
        if coord is None:
            bad_bit_ids.append(bit_id)
            details.append(f"bit_id={bit_id}: missing OIF coord")
            continue
        if refs is None:
            continue
        row_ref, col_ref = refs
        if coord.R != row_ref.component_id or coord.C != col_ref.component_id:
            bad_bit_ids.append(bit_id)
            details.append(
                f"bit_id={bit_id}: OIF coord R/C mismatch ({coord.R},{coord.C})"
            )
        if coord.r != row_ref.bit_pos or coord.c != col_ref.bit_pos:
            bad_bit_ids.append(bit_id)
            details.append(
                f"bit_id={bit_id}: OIF coord r/c mismatch ({coord.r},{coord.c})"
            )

    uniq_bad = sorted(set(bad_bit_ids))
    return CoverageReport(
        ok=len(uniq_bad) == 0,
        total_bits=total_bits,
        bad_bit_ids=uniq_bad,
        details=details,
        coverage_count=coverage_count,
    )


def render_mapping_summary(
    mapping: OFECMapping,
    max_bit_examples: int = 4,
    max_component_examples: int = 4,
) -> str:
    lines: list[str] = [f"OFEC Mapping Summary: B={mapping.B}, N={mapping.N}"]
    lines.append("Sample bit -> component refs:")
    for bit_id in range(min(mapping.B * mapping.N, max_bit_examples)):
        a, b = mapping.bit_to_components[bit_id]
        lines.append(
            f"  bit_id={bit_id} -> "
            f"{a.axis}[{a.component_id}]@{a.bit_pos}, "
            f"{b.axis}[{b.component_id}]@{b.bit_pos}"
        )

    lines.append("Sample component -> bit set:")
    keys = list(mapping.component_to_bits.keys())
    for key in keys[:max_component_examples]:
        bit_ids = mapping.component_to_bits[key]
        preview = ", ".join(str(x) for x in bit_ids[:6])
        suffix = " ..." if len(bit_ids) > 6 else ""
        lines.append(f"  {key[0]}[{key[1]}] -> [{preview}{suffix}]")
    return "\n".join(lines)


def render_bit_mapping(mapping: OFECMapping, bit_id: int) -> str:
    max_bit_id = mapping.B * mapping.N - 1
    if bit_id < 0 or bit_id > max_bit_id:
        raise ValueError(f"bit_id must be in [0, {max_bit_id}], got {bit_id}")
    a, b = mapping.bit_to_components[bit_id]
    oif = mapping.bit_to_oif_coord[bit_id]
    return (
        f"bit_id={bit_id} -> "
        f"{a.axis}[{a.component_id}]@{a.bit_pos}, "
        f"{b.axis}[{b.component_id}]@{b.bit_pos}, "
        f"OIF{{R={oif.R},C={oif.C},r={oif.r},c={oif.c}}}"
    )


def render_component_coverage(
    mapping: OFECMapping,
    axis: str,
    component_id: int,
    max_examples: int = 16,
) -> str:
    if axis not in ("row", "col"):
        raise ValueError(f"axis must be 'row' or 'col', got {axis}")
    limit = mapping.B if axis == "row" else mapping.N
    if component_id < 0 or component_id >= limit:
        raise ValueError(
            f"component_id for axis={axis} must be in [0, {limit - 1}], got {component_id}"
        )
    bit_ids = mapping.component_to_bits[(axis, component_id)]
    preview = ", ".join(str(x) for x in bit_ids[:max_examples])
    suffix = " ..." if len(bit_ids) > max_examples else ""
    return f"{axis}[{component_id}] covers {len(bit_ids)} bits: [{preview}{suffix}]"


class OFECEncoder:
    def __init__(self, config: OFECConfig, component_code: ComponentCode) -> None:
        self.config = config
        self.component_code = component_code
        self.mapping = _build_mapping(B=config.B, N=config.N)
        self._rng = np.random.default_rng(config.seed)
        if component_code.k < max(config.B, config.N):
            raise ValueError(
                f"component_code.k={component_code.k} must be >= max(B, N)={max(config.B, config.N)}"
            )

    def generate_random_info_bits(self) -> NDArray[np.uint8]:
        return self._rng.integers(
            0, 2, size=(self.config.B, self.config.N), dtype=np.uint8
        )

    def encode(self, info_bits: NDArray[np.uint8]) -> OFECEncodedBlock:
        bits = np.asarray(info_bits, dtype=np.uint8)
        if bits.shape != (self.config.B, self.config.N):
            raise ValueError(
                f"info_bits shape must be ({self.config.B}, {self.config.N}), got {bits.shape}"
            )
        if np.any((bits != 0) & (bits != 1)):
            raise ValueError("info_bits must be binary (0/1)")

        row_codewords = np.zeros(
            (self.config.B, self.component_code.n), dtype=np.uint8
        )
        col_codewords = np.zeros(
            (self.config.N, self.component_code.n), dtype=np.uint8
        )

        # TODO(research-simplification): this phase-1 encoder maps information bits
        # to the leading component-code systematic positions with zero padding.
        # This is intentionally simplified for topology and indexing validation.
        # 行方向编码：把第 r 行信息比特放入组件码字前 N 位。
        for r in range(self.config.B):
            row_info = np.zeros(self.component_code.k, dtype=np.uint8)
            row_info[: self.config.N] = bits[r, :]
            row_codewords[r, :] = self.component_code.encode(row_info)

        # 列方向编码：把第 c 列信息比特放入组件码字前 B 位。
        for c in range(self.config.N):
            col_info = np.zeros(self.component_code.k, dtype=np.uint8)
            col_info[: self.config.B] = bits[:, c]
            col_codewords[c, :] = self.component_code.encode(col_info)

        # TODO(standard-gap): align exact OFEC weaving/interleaving and parity
        # placement to OIF/OpenROADM mapping semantics ({R,C,r,c} detail level).
        # 输出顺序固定为：先所有 row codewords，再所有 col codewords。
        flattened = np.concatenate([row_codewords.reshape(-1), col_codewords.reshape(-1)])

        return OFECEncodedBlock(
            info_bits_matrix=bits.copy(),
            row_codewords=row_codewords,
            col_codewords=col_codewords,
            flattened_bits=flattened,
        )
