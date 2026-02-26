from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ofec_research.component_code import (
    ComponentCodeConfig,
    build_component_code,
    get_component_code_build_meta,
)
from ofec_research.config import load_app_config
from ofec_research.ibdd import IBDDConfig, IBDDRunner
from ofec_research.ofec import OFECConfig, OFECEncoder
from ofec_research.visualization import generate_ibdd_visualization


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Visualize iBDD success/failure by comparing truth vs decoded bits."
    )
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    parser.add_argument(
        "--output-dir",
        default="artifacts/ibdd_visualization",
        help="Directory to write visualization outputs",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for random bit/flip generation")
    parser.add_argument("--flip-count", type=int, default=8, help="Injected bit flips before iBDD")
    parser.add_argument("--prefix", default="ibdd_case", help="Output file prefix")
    parser.add_argument("--scale", type=int, default=6, help="Pixel scale per bit")
    args = parser.parse_args()

    app = load_app_config(Path(args.config))
    component = build_component_code(
        ComponentCodeConfig(
            backend=app.component_code.backend,
            strict_backend=app.component_code.strict_backend,
            device=app.component_code.device,
            dtype=app.component_code.dtype,
        )
    )
    ofec_cfg = OFECConfig(
        component_n=app.ofec.component_n,
        component_k=app.ofec.component_k,
        component_t=app.ofec.component_t,
        B=app.ofec.B,
        N=app.ofec.N,
        standard_profile=app.ofec.standard_profile,
        seed=args.seed,
        dtype=app.ofec.dtype,
        device=app.ofec.device,
    )

    encoder = OFECEncoder(config=ofec_cfg, component_code=component)
    info = encoder.generate_random_info_bits()
    encoded = encoder.encode(info)

    hard = encoded.info_bits_matrix.copy()
    rng = np.random.default_rng(args.seed)
    for _ in range(max(0, int(args.flip_count))):
        r = int(rng.integers(0, ofec_cfg.B))
        c = int(rng.integers(0, ofec_cfg.N))
        hard[r, c] ^= 1

    ibdd_result = IBDDRunner(
        component_code=component,
        mapping_B=ofec_cfg.B,
        mapping_N=ofec_cfg.N,
    ).run(
        encoded_block=encoded,
        config=IBDDConfig(
            iter_num=app.ibdd.iter_num,
            seed=args.seed,
            decoder_type=app.ibdd.decoder_type,
            device=app.ibdd.device,
            dtype=app.ibdd.dtype,
            early_stop_no_correction=app.ibdd.early_stop_no_correction,
        ),
        initial_hard_bits=hard,
    )

    outputs = generate_ibdd_visualization(
        encoded_block=encoded,
        ibdd_result=ibdd_result,
        out_dir=Path(args.output_dir),
        prefix=args.prefix,
        scale=args.scale,
    )

    summary_path = Path(outputs["summary_json"])
    summary = __import__("json").loads(summary_path.read_text(encoding="utf-8"))
    meta = get_component_code_build_meta(component)
    print(
        "component_backend: "
        f"requested={meta.get('requested_backend', 'n/a')}, "
        f"active={meta.get('active_backend', 'n/a')}"
    )
    print(f"decoded_success: {summary['decoded_success']}")
    print(f"pre_error_bits: {summary['pre_error_bits']}")
    print(f"post_error_bits: {summary['post_error_bits']}")
    print(f"corrected_bits: {summary['corrected_bits']}")
    print(f"unresolved_bits: {summary['unresolved_bits']}")
    print(f"summary_json: {outputs['summary_json']}")
    print(f"unresolved_png: {outputs['unresolved_png']}")
    print(f"before_error_png: {outputs['before_error_png']}")
    print(f"after_error_png: {outputs['after_error_png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
