"""Unit tests for properties module."""

import numpy as np
import pytest
from pymatgen.core import Composition

from phonon_prediction.properties import (
    PhononReport,
    thz_to_kelvin,
    evcell_to_kjmol,
    compute_max_freq_K,
    compute_dynamical_stability,
    compute_sound_velocity_from_phonopy,
    _count_formula_units,
)


def test_count_formula_units_si8():
    """Si8 → 8 formula units."""
    assert _count_formula_units(Composition("Si8")) == 8


def test_count_formula_units_single_atom():
    """Si1 → 1 formula unit."""
    assert _count_formula_units(Composition("Si1")) == 1


def test_count_formula_units_binary():
    """Na4Cl4 → 4 formula units of NaCl."""
    assert _count_formula_units(Composition("Na4Cl4")) == 4


def test_count_formula_units_complex():
    """Mg2Al4Si8O24 → 2 formula units of MgAl2Si4O12."""
    assert _count_formula_units(Composition("Mg2Al4Si8O24")) == 2


def test_thz_to_kelvin():
    """1 THz ≈ 47.99 K."""
    assert abs(thz_to_kelvin(1.0) - 47.9924) < 0.01
    assert abs(thz_to_kelvin(0.0)) == 0.0


def test_evcell_to_kjmol_per_formula():
    """Convert eV per cell to kJ/mol given number of formula units."""
    # 1 eV = 96.485 kJ/mol
    assert abs(evcell_to_kjmol(-1.0, 2) - (-48.2425)) < 0.01


def test_compute_max_freq_K_from_frequencies():
    """compute_max_freq_K returns absolute maximum of frequency array in K."""
    freqs_THz = np.array([1.0, 2.0, -3.0, 0.5])
    max_k = compute_max_freq_K(freqs_THz)
    assert abs(max_k - 3.0 * 47.9924) < 0.01


def test_compute_dynamical_stability_all_positive():
    """If all freqs > -50 K, structure is stable."""
    freqs_K = np.array([10.0, 20.0, 30.0])
    assert compute_dynamical_stability(freqs_K, threshold_K=-50.0) is True


def test_compute_dynamical_stability_has_imaginary():
    """If any freq < -50 K, structure is unstable."""
    freqs_K = np.array([10.0, -100.0, 30.0])
    assert compute_dynamical_stability(freqs_K, threshold_K=-50.0) is False


def test_compute_dynamical_stability_small_negative_allowed():
    """Small negative freqs between -50 and 0 K are tolerated."""
    freqs_K = np.array([10.0, -10.0, 30.0])
    assert compute_dynamical_stability(freqs_K, threshold_K=-50.0) is True


def test_compute_sound_velocity_from_phonopy_with_mock():
    """compute_sound_velocity_from_phonopy returns a finite positive number for a
    fake phonopy object that returns finite group velocities."""
    class FakePhonopy:
        def __init__(self):
            self.calls = 0
        def get_group_velocity_at_q(self, q):
            self.calls += 1
            # 3 acoustic branches × 3 cartesian components, m/s
            return np.array([[300.0, 0.0, 0.0],
                             [0.0, 300.0, 0.0],
                             [0.0, 0.0, 300.0]])

    v = compute_sound_velocity_from_phonopy(FakePhonopy())
    assert v > 0
    # For each axis i, take mean of gv[:3, i]: e.g. axis 0 → mean(300, 0, 0) = 100
    # Three axes all give 100 → overall mean = 100
    assert abs(v - 100.0) < 0.1
