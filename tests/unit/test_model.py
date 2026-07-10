"""Unit tests for the multi-backend model module."""

import pytest

from phonon_prediction.model import list_backends, default_models, BACKENDS, _load_m3gnet, _load_orb, _load_sevennet, _load_mattersim, _load_mace


def test_list_backends_returns_all_5():
    """list_backends() returns the 5 supported backends."""
    backends = list_backends()
    assert set(backends) == {"m3gnet", "orb", "sevennet", "mattersim", "mace"}


def test_default_models_contains_all_5():
    """default_models() has a default for each backend."""
    defaults = default_models()
    assert len(defaults) == 5
    for b in ("m3gnet", "orb", "sevennet", "mattersim", "mace"):
        assert b in defaults


def test_default_m3gnet_model():
    """Default M3GNet model is the 2025 PBE version."""
    defaults = default_models()
    assert "2025" in defaults["m3gnet"]


def test_default_orb_model_is_v3():
    """Default ORB model is v3 conservative."""
    defaults = default_models()
    assert "v3" in defaults["orb"]


def test_default_sevennet_is_l3i5():
    """Default SevenNet is 7net-l3i5 (latest recommended)."""
    defaults = default_models()
    assert defaults["sevennet"] == "7net-l3i5"


def test_default_mattersim_is_5M():
    """Default MatterSim is the 5M parameter version."""
    defaults = default_models()
    assert "5M" in defaults["mattersim"]


def test_default_mace_is_medium():
    """Default MACE is medium variant."""
    defaults = default_models()
    assert defaults["mace"] == "medium"


def test_load_calculator_unknown_backend_raises():
    """load_calculator raises ValueError on unknown backend."""
    from phonon_prediction.model import load_calculator
    with pytest.raises(ValueError, match="Unknown backend"):
        load_calculator(backend="not_a_real_backend")


def test_backends_registry_has_loaders():
    """Every backend in BACKENDS has a loader function."""
    for backend, (default_model, loader) in BACKENDS.items():
        assert callable(loader), f"backend '{backend}' has no callable loader"
        assert isinstance(default_model, str), f"backend '{backend}' default model is not a string"
        assert len(default_model) > 0, f"backend '{backend}' has empty default model"


def test_backend_loaders_are_callable():
    """All 5 backend loader functions are individually callable references."""
    for name, loader in [
        ("m3gnet", _load_m3gnet),
        ("orb", _load_orb),
        ("sevennet", _load_sevennet),
        ("mattersim", _load_mattersim),
        ("mace", _load_mace),
    ]:
        assert callable(loader), f"{name} loader is not callable"
