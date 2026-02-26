from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import Any

from .base import ComponentCode
from .placeholder_ebch import PlaceholderEBCH256239Adapter
from .real_ebch import RealEBCH256239Adapter


@dataclass(frozen=True)
class ComponentCodeConfig:
    backend: str = "placeholder"
    strict_backend: bool = False
    device: str = "cpu"
    dtype: str = "uint8"


def _attach_build_meta(component_code: ComponentCode, meta: dict[str, Any]) -> ComponentCode:
    setattr(component_code, "_build_meta", dict(meta))
    return component_code


def get_component_code_build_meta(component_code: ComponentCode) -> dict[str, Any]:
    meta = getattr(component_code, "_build_meta", None)
    if isinstance(meta, dict):
        return dict(meta)
    return {}


def build_component_code(config: ComponentCodeConfig) -> ComponentCode:
    backend = config.backend.strip().lower()
    if backend == "":
        raise ValueError("component-code backend must not be empty")

    if backend == "placeholder":
        return _attach_build_meta(
            PlaceholderEBCH256239Adapter(),
            {
                "requested_backend": "placeholder",
                "active_backend": "placeholder",
                "fallback_used": False,
                "strict_backend": config.strict_backend,
                "device": config.device,
                "dtype": config.dtype,
            },
        )

    if backend == "real_ebch":
        if RealEBCH256239Adapter.is_dependency_available():
            adapter = RealEBCH256239Adapter(device=config.device, dtype=config.dtype)
            return _attach_build_meta(
                adapter,
                {
                    "requested_backend": "real_ebch",
                    "active_backend": "real_ebch",
                    "fallback_used": False,
                    "strict_backend": config.strict_backend,
                    "device": config.device,
                    "dtype": config.dtype,
                },
            )

        fallback_reason = "dependency missing for backend='real_ebch'"
        if config.strict_backend:
            raise RuntimeError(
                "strict_backend=True and backend='real_ebch' is unavailable: "
                f"{fallback_reason}"
            )
        warnings.warn(
            "backend='real_ebch' unavailable, fallback to placeholder backend.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _attach_build_meta(
            PlaceholderEBCH256239Adapter(),
            {
                "requested_backend": "real_ebch",
                "active_backend": "placeholder",
                "fallback_used": True,
                "fallback_reason": fallback_reason,
                "strict_backend": config.strict_backend,
                "device": config.device,
                "dtype": config.dtype,
            },
        )

    raise ValueError(
        f"unsupported component-code backend='{config.backend}', "
        "expected one of: ['placeholder', 'real_ebch']"
    )

