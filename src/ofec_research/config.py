from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import yaml


@dataclass(frozen=True)
class SimulationConfig:
    decoder_type: str
    iter_num: int
    snr_db: float
    esn0_db: float | None
    bits_per_symbol: int
    code_rate: float
    num_frames: int
    seed: int
    device: str


def snr_db_to_esn0_db(snr_db: float, bits_per_symbol: int, code_rate: float) -> float:
    return snr_db - 10.0 * math.log10(bits_per_symbol * code_rate)


def load_config(path: Path) -> SimulationConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    sim = raw["simulation"]
    esn0_db = sim.get("esn0_db")
    if esn0_db is None:
        esn0_db = snr_db_to_esn0_db(
            snr_db=float(sim["snr_db"]),
            bits_per_symbol=int(sim["bits_per_symbol"]),
            code_rate=float(sim["code_rate"]),
        )
    return SimulationConfig(
        decoder_type=str(sim["decoder_type"]),
        iter_num=int(sim["iter_num"]),
        snr_db=float(sim["snr_db"]),
        esn0_db=float(esn0_db),
        bits_per_symbol=int(sim["bits_per_symbol"]),
        code_rate=float(sim["code_rate"]),
        num_frames=int(sim["num_frames"]),
        seed=int(sim["seed"]),
        device=str(sim["device"]),
    )

