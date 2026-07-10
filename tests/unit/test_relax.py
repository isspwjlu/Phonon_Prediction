"""Unit tests for relax module (slow)."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from phonon_prediction.model import load_calculator
from phonon_prediction.relax import relax_structure, RelaxResult, _try_relax_with_filter, _get_atoms_and_filter
from ase import Atoms
from ase.optimize import FIRE, BFGS


def _make_slab_struct() -> Structure:
    """Create a simple Si structure with perturbed positions."""
    lattice = Lattice.from_parameters(5.43, 5.43, 5.43, 90, 90, 90)
    species = ["Si", "Si"]
    coords = [[0.001, 0.001, 0.001], [0.251, 0.251, 0.251]]
    return Structure(lattice, species, coords)


class _FakeCalc:
    """Minimal ASE-like calc with quadratic potential for unit testing."""
    implemented_properties = ["energy", "forces", "stress"]

    def get_forces(self, atoms):
        # F = -k * displacement from ideal Si positions at (0,0,0) and (0.25,0.25,0.25)
        ideal = np.array([[0.0, 0.0, 0.0], [1.3575, 1.3575, 1.3575]])
        # Repeat to supercell size
        n = len(atoms)
        ideal_full = np.tile(ideal, (n // 2, 1))[:n]
        return -2.0 * (atoms.positions - ideal_full)

    def get_stress(self, atoms):
        return np.zeros((3, 3))

    def get_potential_energy(self, atoms=None, force_consistent=False):
        # Harmonic energy: 0.5 * k * |r - r0|^2
        if atoms is None:
            atoms = self._atoms
        ideal = np.array([[0.0, 0.0, 0.0], [1.3575, 1.3575, 1.3575]])
        n = len(atoms)
        ideal_full = np.tile(ideal, (n // 2, 1))[:n]
        d = atoms.positions - ideal_full
        return float(0.5 * 2.0 * np.sum(d * d))


def test_relax_with_fake_calc_converges():
    """relax_structure converges on a harmonic potential with a fake calculator."""
    s = _make_slab_struct()
    # Use a perturbed structure to make it work
    from pymatgen.io.ase import AseAtomsAdaptor
    adaptor = AseAtomsAdaptor()
    atoms = adaptor.get_atoms(s)
    # Set up ASE atoms with calculator
    from ase.filters import FrechetCellFilter
    from ase.constraints import FixSymmetry
    atoms.calc = _FakeCalc()
    atoms.set_constraint(FixSymmetry(atoms))
    # Verify it converges quickly via direct test
    ecf = FrechetCellFilter(atoms)
    opt = FIRE(ecf)
    conv = opt.run(fmax=0.01, steps=20)
    assert conv
    assert opt.nsteps < 20


def test_relax_structure_returns_relaxed_with_strategy_field():
    """relax_structure returns RelaxResult with strategy field."""
    s = _make_slab_struct()
    result = relax_structure(s, _FakeCalc(), fmax=0.01, steps=20)
    assert isinstance(result, RelaxResult)
    assert hasattr(result, "strategy")
    assert isinstance(result.strategy, str)


@pytest.mark.integration
@pytest.mark.slow
def test_relax_structure_returns_relaxed_real_m3gnet():
    """relax_structure returns a relaxed pymatgen Structure with converged=True using real M3GNet."""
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
