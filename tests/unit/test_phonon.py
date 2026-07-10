"""Unit tests for phonon module (slow)."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from phonon_prediction.model import load_calculator
from phonon_prediction.phonon import build_and_compute, PhononData


def _make_si() -> Structure:
    """Si primitive cell (2 atoms in conventional diamond cubic)."""
    a = 5.43
    lattice = Lattice.from_parameters(a, a, a, 90, 90, 90)
    species = ["Si", "Si"]
    coords = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
    return Structure(lattice, species, coords)


class _HarmonicCalc:
    """Stand-in calculator: produces a restoring force F = -k * displacement.

    The "force constant" is the identity, which gives non-zero force constants
    and finite, non-trivial frequencies.
    """

    def __init__(self, k: float = 5.0):
        self.k = k
        self.implemented_properties = ["energy", "forces"]

    def get_forces(self, atoms):
        # Forces = -k * (r - r0); for finite displacements, this is non-zero.
        # We mock the "restoring" force on the displaced atom only.
        forces = np.zeros((len(atoms), 3))
        # Heuristic: every atom is slightly displaced from its "ideal" position
        # We add a small linear restoring force proportional to coordinates.
        forces = -self.k * atoms.positions
        return forces


def test_build_and_compute_with_mock_calculator():
    """build_and_compute works end-to-end with a fake harmonic calculator."""
    s = _make_si()
    calc = _HarmonicCalc()
    data = build_and_compute(
        s, calc,
        supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        displacement=0.01,
        mesh=(5, 5, 5),
    )
    assert isinstance(data, PhononData)
    fc = data.phonopy.force_constants
    # 2 atoms primitive × 2×2×2 supercell = 16 atoms in supercell
    assert fc.shape[0] == fc.shape[1] == 16
    assert fc.shape[2:] == (3, 3)
    assert np.all(np.isfinite(fc))
    # commensurate frequencies shape: (n_q, 3 * n_primitive_atoms)
    n_modes = 3 * 2  # 2 atoms in primitive cell
    assert data.commensurate_frequencies.shape[1] == n_modes


@pytest.mark.integration
@pytest.mark.slow
def test_build_and_compute_returns_phonon_data():
    """build_and_compute returns a PhononData with finite force constants."""
    calc = load_calculator(model_name="M3GNet-MP-2021.2.8-PES", device="cpu")
    s = _make_si()
    data = build_and_compute(
        s, calc,
        supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        displacement=0.01,
        mesh=(10, 10, 10),
    )
    assert isinstance(data, PhononData)
    assert data.phonopy is not None
    fc = data.phonopy.force_constants
    assert fc.shape[0] == fc.shape[1]  # (N_atoms, N_atoms)
    assert fc.shape[2:] == (3, 3)
    assert np.all(np.isfinite(fc))


@pytest.mark.integration
@pytest.mark.slow
def test_build_and_compute_commensurate_frequencies_shape():
    """build_and_compute returns commensurate frequencies with right shape."""
    calc = load_calculator(model_name="M3GNet-MP-2021.2.8-PES", device="cpu")
    s = _make_si()
    data = build_and_compute(
        s, calc,
        supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        displacement=0.01,
        mesh=(10, 10, 10),
    )
    n_q = data.commensurate_frequencies.shape[0]
    n_modes = 3 * 2  # 3 * n_atoms
    assert data.commensurate_frequencies.shape == (n_q, n_modes)
