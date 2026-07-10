"""Geometry relaxation using M3GNet forces and stress."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS, FIRE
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
    strategy: str            # which strategy succeeded (or "all_failed")


class UnphysicalForcesError(RuntimeError):
    """Raised when M3GNet produces forces > 10000 eV/Å²."""


def _observer_factory(atoms: Atoms):
    """Return an observer function that aborts on unphysical forces."""
    def _observer():
        forces = atoms.get_forces()
        fmax2 = (forces ** 2).sum(axis=1).max()
        if fmax2 > 10000.0 ** 2:
            raise UnphysicalForcesError(
                f"Max force {np.sqrt(fmax2):.1f} eV/Å exceeds 10000; aborting."
            )
    return _observer


def _try_relax_with_filter(atoms: Atoms, filter_obj, optimizer_cls, fmax: float, steps: int, label: str):
    """Run one optimizer on the given filter (or atoms) and return (converged, nsteps)."""
    opt = optimizer_cls(filter_obj)
    opt.attach(_observer_factory(atoms), interval=1)
    try:
        converged = opt.run(fmax=fmax, steps=steps)
    except UnphysicalForcesError:
        return False, opt.nsteps
    return bool(converged), opt.nsteps


def _get_atoms_and_filter(atoms: Atoms, relax_cell: bool, fix_symmetry: bool):
    """Return a fresh (atoms, filter) pair with the given constraints."""
    fresh = atoms.copy()
    fresh.calc = atoms.calc
    if fix_symmetry:
        fresh.set_constraint(FixSymmetry(fresh))
    if relax_cell:
        filter_obj = FrechetCellFilter(fresh)
    else:
        filter_obj = fresh
    return fresh, filter_obj


def relax_structure(
    structure: Structure,
    calculator,
    fmax: float = 0.005,
    steps: int = 500,
    fix_symmetry: bool = True,
    relax_cell: bool = True,
) -> RelaxResult:
    """Relax a pymatgen Structure using M3GNet via ASE.

    Multi-strategy relaxation (4 attempts):
      1. FIRE with symmetry, full cell+ion
      2. BFGS with symmetry, full cell+ion
      3. FIRE without symmetry, full cell+ion
      4. FIRE with symmetry, ions only (no cell)

    The first successful strategy is returned. If all fail, returns
    the best (lowest-energy) result from any strategy.
    """
    adaptor = AseAtomsAdaptor()
    atoms: Atoms = adaptor.get_atoms(structure)
    atoms.calc = calculator

    initial_energy = float(atoms.get_potential_energy())

    strategies = [
        ("FIRE+sym+cell", FIRE, True, True),
        ("BFGS+sym+cell", BFGS, True, True),
        ("FIRE+nosym+cell", FIRE, False, True),
        ("FIRE+sym+ions", FIRE, True, False),
    ]

    best = None  # (energy, atoms, strategy, nsteps)
    for label, opt_cls, use_sym, use_cell in strategies:
        try:
            fresh, filt = _get_atoms_and_filter(atoms, use_cell, use_sym)
            conv, nstep = _try_relax_with_filter(
                fresh, filt, opt_cls, fmax, steps, label
            )
        except Exception:
            continue
        if not conv:
            continue
        final_atoms = filt.atoms if use_cell else filt
        e = float(final_atoms.get_potential_energy())
        if best is None or e < best[0]:
            best = (e, final_atoms, label, nstep)
        # If strategy succeeded with very tight convergence, no need to try more
        if conv and label == "FIRE+sym+cell":
            break

    if best is None:
        # All strategies failed; return the original structure with converged=False
        return RelaxResult(
            structure=structure, energy=initial_energy,
            stress=np.zeros((3, 3)), converged=False, n_steps=steps * 4,
            strategy="all_failed",
        )

    e, final_atoms, label, nstep = best
    stress_GPa = np.asarray(final_atoms.get_stress(voigt=False)) * 160.21766208
    pmg_struct = adaptor.get_structure(final_atoms)
    return RelaxResult(
        structure=pmg_struct, energy=e, stress=stress_GPa,
        converged=True, n_steps=nstep, strategy=label,
    )
