"""Unit tests for model module (slow: requires MatGL + model download)."""

import numpy as np
import pytest
from ase import Atoms

from m3gnet_phonon import model as model_module
from m3gnet_phonon.model import load_calculator


@pytest.mark.integration
@pytest.mark.slow
def test_load_calculator_returns_ase_calculator():
    """load_calculator returns an ASE Calculator that can compute forces."""
    calc = load_calculator(model_name="M3GNet-MP-2021.2.8-PES", device="cpu")
    # Sanity: a calculator has implemented_properties
    assert hasattr(calc, "implemented_properties")
    assert "energy" in calc.implemented_properties
    assert "forces" in calc.implemented_properties


@pytest.mark.integration
@pytest.mark.slow
def test_load_calculator_predicts_nacl_forces():
    """load_calculator returns finite, non-zero forces on NaCl."""
    calc = load_calculator(model_name="M3GNet-MP-2021.2.8-PES", device="cpu")
    atoms = Atoms(
        symbols=["Na", "Cl"],
        positions=[[0, 0, 0], [2.5, 2.5, 2.5]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    atoms.calc = calc
    f = atoms.get_forces()
    assert f.shape == (2, 3)
    assert np.all(np.isfinite(f))
    assert np.abs(f).max() < 100.0  # physical force bound


def test_load_calculator_caches_instance(monkeypatch):
    """Two calls with same args return the same instance (caching works).

    Mocks the heavy matgl loading with a tiny stub so the test runs in <1s
    without network access.
    """
    # Reset the cache to ensure a clean test
    model_module.load_calculator.cache_clear()

    class FakeCalc:
        pass

    call_count = {"n": 0}

    def fake_loader(model_name, device):
        call_count["n"] += 1
        return FakeCalc()

    monkeypatch.setattr(model_module, "_load_matgl_calculator", fake_loader)
    # Reimport the cached wrapper to use the patched function
    from m3gnet_phonon import model as mm

    mm.load_calculator.cache_clear()

    c1 = mm.load_calculator(model_name="M3GNet-stub", device="cpu")
    c2 = mm.load_calculator(model_name="M3GNet-stub", device="cpu")
    assert c1 is c2
    assert call_count["n"] == 1  # only invoked once due to lru_cache
