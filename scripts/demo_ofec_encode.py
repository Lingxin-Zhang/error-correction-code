from __future__ import annotations

from pathlib import Path

from ofec_research.component_code import PlaceholderEBCH256239Adapter
from ofec_research.config import load_app_config
from ofec_research.ofec import (
    OFECConfig,
    OFECEncoder,
    render_bit_mapping,
    render_component_coverage,
    render_mapping_summary,
    validate_double_coverage,
)
from ofec_research.run_metadata import write_run_metadata


def main() -> int:
    app = load_app_config(Path("configs/default.yaml"))
    sim = app.simulation
    ofec = app.ofec
    component = PlaceholderEBCH256239Adapter()
    ofec_cfg = OFECConfig(
        component_n=ofec.component_n if ofec.component_n is not None else component.n,
        component_k=ofec.component_k if ofec.component_k is not None else component.k,
        component_t=ofec.component_t,
        B=ofec.B,
        N=ofec.N,
        seed=sim.seed,
        dtype=ofec.dtype,
        device=ofec.device,
    )
    encoder = OFECEncoder(config=ofec_cfg, component_code=component)
    info = encoder.generate_random_info_bits()
    encoded = encoder.encode(info)
    report = validate_double_coverage(encoder.mapping)

    print(render_mapping_summary(encoder.mapping))
    print(render_bit_mapping(encoder.mapping, bit_id=0))
    print(render_component_coverage(encoder.mapping, axis="row", component_id=0))
    print(f"double coverage ok: {report.ok}")
    print(f"info_bits shape: {encoded.info_bits_matrix.shape}")
    print(f"row_codewords shape: {encoded.row_codewords.shape}")
    print(f"col_codewords shape: {encoded.col_codewords.shape}")
    print(f"flattened length: {encoded.flattened_bits.size}")

    out = write_run_metadata(
        artifacts_dir=Path("artifacts"),
        payload={
            "task": "ofec_encode_only",
            "decoder_type": sim.decoder_type,
            "iter_num": sim.iter_num,
            "snr_db": sim.snr_db,
            "esn0_db": sim.esn0_db,
            "seed": sim.seed,
        },
    )
    print(f"metadata written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
