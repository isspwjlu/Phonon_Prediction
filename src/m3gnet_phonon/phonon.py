"""Phonopy wrapper: build, displace, compute force constants via M3GNet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import phonopy
from phonopy.harmonic.dynmat_to_fc import get_commensurate_points
from phonopy.structure.atoms import PhonopyAtoms
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor


@dataclass(frozen=True)
class PhononData:
    """Result of phonon force-constant computation."""

    phonopy: phonopy.Phonopy
    commensurate_frequencies: np.ndarray  # (n_q, 3*n_atoms) in THz
    commensurate_qpoints: np.ndarray     # (n_q, 3)
    mesh: tuple[int, int, int]


def build_and_compute(
    structure: Structure,
    calculator,
    supercell_matrix: Sequence[Sequence[int]] = ((2, 0, 0), (0, 2, 0), (0, 0, 2)),
    displacement: float = 0.01,
    mesh: tuple[int, int, int] = (20, 20, 20),
) -> PhononData:
    """Build a Phonopy object, generate displacements, collect M3GNet forces,
    and produce symmetrized force constants.
    """
    adaptor = AseAtomsAdaptor()
    atoms = adaptor.get_atoms(structure)
    cell = atoms.get_cell()
    scaled_positions = atoms.get_scaled_positions()
    symbols = atoms.get_chemical_symbols()

    unit = PhonopyAtoms(
        cell=cell, scaled_positions=scaled_positions, symbols=symbols
    )
    ph = phonopy.Phonopy(unit, supercell_matrix=list(supercell_matrix))
    ph.generate_displacements(distance=displacement, is_diagonal=False)

    forces_list = []
    for supercell in ph.supercells_with_displacements:
        # supercell is a PhonopyAtoms object
        sa = adaptor.get_atoms(
            Structure(
                lattice=supercell.cell,
                species=supercell.symbols,
                coords=supercell.scaled_positions,
                coords_are_cartesian=False,
            )
        )
        sa.calc = calculator
        f = np.asarray(sa.get_forces())
        # Remove drift force (acoustic sum rule)
        drift = f.sum(axis=0)
        f -= drift / f.shape[0]
        forces_list.append(f)

    ph.forces = forces_list
    ph.produce_force_constants()
    ph.symmetrize_force_constants()

    # Store the calculator on the phonopy object for later use (e.g., band
    # structure recomputation with seekpath)
    ph._calculator = calculator

    # Commensurate q-points (those matching the supercell)
    commensurate_q = get_commensurate_points(ph.supercell_matrix)
    freqs = np.array([ph.get_frequencies(q) for q in commensurate_q])

    return PhononData(
        phonopy=ph,
        commensurate_frequencies=freqs,
        commensurate_qpoints=np.asarray(commensurate_q),
        mesh=mesh,
    )
