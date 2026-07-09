"""Unit tests for relax module (slow)."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from m3gnet_phonon.model import load_calculator
from m3gnet_phonon.relax import relax_structure, RelaxResult


def _make_slab_struct() -> Structure:
    """Create a simple Si structure with perturbed positions."""
    lattice = Lattice.from_parameters(5.43, 5.43, 5.43, 90, 90, 90)
    species = ["Si", "Si"]
    coords = [[0.001, 0.001, 0.001], [0.251, 0.251, 0.251]]
    return Structure(lattice, species, coords)


@pytest.mark.integration
@pytest.mark.slow
def test_relax_structure_returns_relaxed():
    """relax_structure returns a relaxed pymatgen Structure with converged=True."""
    calc = load_calculator(model_name="M3GNet-MP-2021.2.8-PES", device="cpu")
    s = _make_slab_struct()
    result = relax_structure(s, calc, fmax=0.01, steps=50)
    assert isinstance(result, RelaxResult)
    assert result.converged is True
    assert result.energy < 0.0
    assert np.all(np.isfinite(result.stress))


@pytest.mark.integration
@pytest.mark.slow
def test_relax_structure_preserves_symmetry_when_requested():
    """With fix_symmetry=True, the space group is preserved."""
    calc = load_calculator(model_name="M3GNet-MP-2021.2.8-PES", device="cpu")
    s = _make_slab_struct()
    result = relax_structure(s, calc, fmax=0.01, steps=50, fix_symmetry=True)
    # Space group should still be detectable (F-43m or Fd-3m for Si)
    assert result.structure.get_space_group_info(symprec=1e-3)[1] in {"F-43m", "F-3m", "Fd-3m"}
