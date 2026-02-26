from __future__ import annotations

import pytest

from ofec_research.component_code import (
    ComponentCodeConfig,
    PlaceholderEBCH256239Adapter,
    RealEBCH256239Adapter,
    build_component_code,
    get_component_code_build_meta,
)


def test_build_component_code_placeholder_backend():
    cfg = ComponentCodeConfig(backend="placeholder", strict_backend=False)
    codec = build_component_code(cfg)
    assert isinstance(codec, PlaceholderEBCH256239Adapter)
    meta = get_component_code_build_meta(codec)
    assert meta["requested_backend"] == "placeholder"
    assert meta["active_backend"] == "placeholder"
    assert meta["fallback_used"] is False


def test_build_component_code_real_ebch_falls_back_when_dependency_missing(monkeypatch):
    monkeypatch.setattr(
        RealEBCH256239Adapter,
        "is_dependency_available",
        staticmethod(lambda: False),
    )
    cfg = ComponentCodeConfig(backend="real_ebch", strict_backend=False)
    codec = build_component_code(cfg)
    assert isinstance(codec, PlaceholderEBCH256239Adapter)
    meta = get_component_code_build_meta(codec)
    assert meta["requested_backend"] == "real_ebch"
    assert meta["active_backend"] == "placeholder"
    assert meta["fallback_used"] is True
    assert "dependency" in meta["fallback_reason"]


def test_build_component_code_real_ebch_active_path():
    cfg = ComponentCodeConfig(backend="real_ebch", strict_backend=True)
    codec = build_component_code(cfg)
    assert isinstance(codec, RealEBCH256239Adapter)
    meta = get_component_code_build_meta(codec)
    assert meta["requested_backend"] == "real_ebch"
    assert meta["active_backend"] == "real_ebch"
    assert meta["fallback_used"] is False


def test_build_component_code_real_ebch_strict_mode_raises(monkeypatch):
    monkeypatch.setattr(
        RealEBCH256239Adapter,
        "is_dependency_available",
        staticmethod(lambda: False),
    )
    cfg = ComponentCodeConfig(backend="real_ebch", strict_backend=True)
    with pytest.raises(RuntimeError, match="strict_backend"):
        build_component_code(cfg)
