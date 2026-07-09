"""Compute the 9 phonon properties from a Phonopy object + relaxation result."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from pymatgen.core import Structure


# ---------- unit conversion helpers ----------

def thz_to_kelvin(freq_THz):
    """Convert frequency from THz to Kelvin.

    1 THz = 33.3564 cm^-1
    1 cm^-1 = 1.4388 K
    1 THz = 33.3564 * 1.4388 = 47.9924 K
    """
    return np.asarray(freq_THz) * 47.9924


def evcell_to_kjmol(energy_eV: float, n_formula_units: int) -> float:
    """Convert energy in eV per cell to kJ/mol per formula unit."""
    if n_formula_units <= 0:
        raise ValueError("n_formula_units must be > 0")
    return energy_eV * 96.485 / n_formula_units


def _count_formula_units(composition) -> int:
    """Return the number of formula units in a pymatgen Composition.

    Uses the GCD of element counts. For Si8 → 8, for Si8O4 → 4, for Na4Cl4 → 4.
    """
    from math import gcd
    from functools import reduce
    counts = [int(round(c)) for c in composition.values()]
    if not counts or any(c <= 0 for c in counts):
        return 1
    return max(1, reduce(gcd, counts))


# ---------- individual property functions (testable in isolation) ----------

def compute_max_freq_K(commensurate_freqs_THz) -> float:
    """Maximum of |freq| across all commensurate q-points and modes, in K."""
    return float(thz_to_kelvin(np.abs(commensurate_freqs_THz).max()))


def compute_dynamical_stability(
    commensurate_freqs_K,
    threshold_K: float = -50.0,
) -> bool:
    """Return True iff all frequencies are >= threshold_K."""
    return bool(np.all(commensurate_freqs_K >= threshold_K))


def compute_sound_velocity_from_phonopy(phonopy_obj) -> float:
    """Average sound velocity (m/s) along x, y, z on the 3 acoustic branches.

    Uses small q-vectors (0.1% of reciprocal lattice) to estimate group velocity.
    """
    velocities = []
    small_dq = 1e-3
    for axis in range(3):
        q = np.zeros(3)
        q[axis] = small_dq
        try:
            gv = phonopy_obj.get_group_velocity_at_q(q)  # (3*N, 3) in m/s
        except Exception:
            continue
        # First 3 rows are the 3 acoustic modes; pick the axis-aligned component
        v_axis = float(gv[:3, axis].mean())
        velocities.append(v_axis)
    if not velocities:
        return 0.0
    return float(np.mean(velocities))


# ---------- full result dataclass ----------

@dataclass
class PhononReport:
    """Aggregated phonon property report for a single structure."""

    material_id: str
    formula: str
    supercell_matrix: list[list[int]]
    mesh: list[int]
    displacement: float
    n_atoms: int
    relax_energy_eV: float
    relax_volume_A3: float
    max_freq_K: float
    entropy_300K_J_per_K_mol: float
    free_energy_300K_kJ_per_mol: float
    heat_capacity_300K_J_per_K_mol: float
    avg_sound_velocity_m_per_s: float
    dynamically_stable: bool
    phonon_dos: dict = field(default_factory=dict)
    phonon_band: dict = field(default_factory=dict)
    force_constants_summary: dict = field(default_factory=dict)
    calculation_time_s: float = 0.0
    status: str = "success"
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- main entry point ----------

def compute_all(
    structure: Structure,
    phonon_data,
    relax_energy_eV: float,
    relax_volume_A3: float,
    temperature: float = 300.0,
    imaginary_threshold_K: float = -50.0,
) -> PhononReport:
    """Compute all 9 phonon properties from a PhononData object.

    Parameters
    ----------
    structure : pymatgen.Structure
        The relaxed structure (used for formula and n_atoms).
    phonon_data : PhononData
        Output from m3gnet_phonon.phonon.build_and_compute.
    relax_energy_eV : float
        Total energy after relaxation (eV per cell).
    relax_volume_A3 : float
        Cell volume after relaxation (A^3).
    temperature : float
        Temperature (K) at which to evaluate thermal properties.
    imaginary_threshold_K : float
        Frequencies below this are considered "imaginary" / unstable.
    """
    t0 = time.time()
    ph = phonon_data.phonopy

    # DOS / mesh must be run FIRST, before run_thermal_properties
    ph.run_mesh(list(phonon_data.mesh))
    mesh_dict = ph.get_mesh_dict()
    freqs_mesh = mesh_dict["frequencies"].flatten()

    # Thermal properties (run on a temperature grid including requested T)
    t_min, t_max = 0.0, max(temperature * 2, 1000.0)
    t_step = max(1, int(temperature / 30)) if temperature > 0 else 10
    temperatures = list(range(int(t_min), int(t_max) + 1, t_step))
    if temperature not in temperatures:
        temperatures.append(int(temperature))
        temperatures = sorted(set(temperatures))
    ph.run_thermal_properties(
        t_step=t_step, t_max=int(t_max), t_min=int(t_min)
    )
    thermal_dict = ph.get_thermal_properties_dict()
    t_arr = np.asarray(thermal_dict["temperatures"])
    idx = int(np.argmin(np.abs(t_arr - temperature)))

    n_formula = _count_formula_units(structure.composition)
    free_kjmol = evcell_to_kjmol(
        float(thermal_dict["free_energy"][idx]), n_formula
    )

    # Max frequency
    max_freq_K = compute_max_freq_K(phonon_data.commensurate_frequencies)

    # Dynamical stability
    commensurate_K = thz_to_kelvin(phonon_data.commensurate_frequencies)
    dyn_stable = compute_dynamical_stability(commensurate_K, imaginary_threshold_K)

    # Sound velocity
    avg_vs = compute_sound_velocity_from_phonopy(ph)

    # Band structure (automatic high-symmetry path)
    try:
        ph.auto_band_structure()
        bs = ph.get_band_structure_dict()
        # Convert numpy arrays to lists; segments have different lengths, so
        # we cannot use np.asarray. Use tolist() on each segment.
        def _seg_to_list(v):
            """Convert phonopy segment data (array-like of array-like) to nested list."""
            out = []
            for seg in v:
                if hasattr(seg, "tolist"):
                    out.append(seg.tolist())
                else:
                    out.append(list(seg))
            return out

        # qpoints is nested: each segment is a list of 3D points
        def _qpoints_to_list(v):
            out = []
            for seg in v:
                seg_list = []
                for pt in seg:
                    if hasattr(pt, "tolist"):
                        seg_list.append(pt.tolist())
                    else:
                        seg_list.append(list(pt))
                out.append(seg_list)
            return out

        phonon_band = {
            "qpoints": _qpoints_to_list(bs.get("qpoints", [])),
            "distances": _seg_to_list(bs.get("distances", [])),
            "frequencies": _seg_to_list(bs.get("frequencies", [])),
        }
    except Exception as e:
        phonon_band = {"error": str(e)}

    # Force constants summary
    fc = ph.force_constants
    fc_summary = {
        "shape": list(fc.shape),
        "norm": float(np.linalg.norm(fc)),
    }

    # DOS dict (raw; output.py bins and plots)
    # mesh_dict["frequencies"] has shape (n_q, n_modes); flatten to 1D list
    phonon_dos = {
        "frequencies_THz": mesh_dict["frequencies"].flatten().tolist(),
    }

    t1 = time.time()

    # supercell matrix as plain list-of-lists
    sm = ph.supercell_matrix
    if hasattr(sm, "tolist"):
        sm = sm.tolist()
    sm = [list(row) for row in sm]

    return PhononReport(
        material_id=structure.composition.reduced_formula,
        formula=structure.composition.formula,
        supercell_matrix=sm,
        mesh=list(phonon_data.mesh),
        displacement=0.01,  # matches build_and_compute default
        n_atoms=len(structure),
        relax_energy_eV=float(relax_energy_eV),
        relax_volume_A3=float(relax_volume_A3),
        max_freq_K=float(max_freq_K),
        entropy_300K_J_per_K_mol=float(thermal_dict["entropy"][idx]),
        free_energy_300K_kJ_per_mol=float(free_kjmol),
        heat_capacity_300K_J_per_K_mol=float(thermal_dict["heat_capacity"][idx]),
        avg_sound_velocity_m_per_s=float(avg_vs),
        dynamically_stable=bool(dyn_stable),
        phonon_dos=phonon_dos,
        phonon_band=phonon_band,
        force_constants_summary=fc_summary,
        calculation_time_s=float(t1 - t0),
        status="success",
    )
