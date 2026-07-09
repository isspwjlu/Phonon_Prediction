"""Geometry relaxation using M3GNet forces and stress."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor


@dataclass(frozen=True)
class RelaxResult:
    """Outcome of a single structure relaxation."""

    structure: Structure
    energy: float            # eV
    stress: np.ndarray       # GPa, shape (3, 3)
    converged: bool
    n_steps: int


class UnphysicalForcesError(RuntimeError):
    """Raised when M3GNet produces forces > 10000 eV/Å²."""


def relax_structure(
    structure: Structure,
    calculator,
    fmax: float = 0.005,
    steps: int = 500,
    fix_symmetry: bool = True,
    relax_cell: bool = True,
) -> RelaxResult:
    """Relax a pymatgen Structure using M3GNet via ASE.

    Uses FIRE optimizer with FrechetCellFilter to allow cell shape relaxation.
    """
    adaptor = AseAtomsAdaptor()
    atoms: Atoms = adaptor.get_atoms(structure)
    atoms.calc = calculator

    if fix_symmetry:
        atoms.set_constraint(FixSymmetry(atoms))

    ecf = FrechetCellFilter(atoms) if relax_cell else atoms

    def _observer():
        nonlocal _unphysical
        forces = atoms.get_forces()
        fmax2 = (forces ** 2).sum(axis=1).max()
        if fmax2 > 10000.0 ** 2:
            _unphysical = True
            raise UnphysicalForcesError(
                f"Max force {np.sqrt(fmax2):.1f} eV/Å exceeds 10000; aborting."
            )

    _unphysical = False
    opt = FIRE(ecf)
    opt.attach(_observer, interval=1)
    try:
        converged = opt.run(fmax=fmax, steps=steps)
    except UnphysicalForcesError:
        # Return a non-converged result; caller can detect
        final_atoms = ecf.atoms if relax_cell else atoms
        return RelaxResult(
            structure=adaptor.get_structure(final_atoms),
            energy=float(final_atoms.get_potential_energy()),
            stress=np.asarray(final_atoms.get_stress(voigt=False)) * 160.21766208,
            converged=False,
            n_steps=opt.nsteps,
        )

    final_atoms = ecf.atoms if relax_cell else atoms
    energy = float(final_atoms.get_potential_energy())
    # ASE stress is in eV/Å^3, convert to GPa (1 eV/Å^3 = 160.21766208 GPa)
    stress_GPa = np.asarray(final_atoms.get_stress(voigt=False)) * 160.21766208

    pmg_struct = adaptor.get_structure(final_atoms)
    n_steps = opt.nsteps

    return RelaxResult(
        structure=pmg_struct,
        energy=energy,
        stress=stress_GPa,
        converged=bool(converged),
        n_steps=n_steps,
    )
