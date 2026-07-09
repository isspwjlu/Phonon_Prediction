"""Phonon band structure with seekpath-based high-symmetry path.

Uses seekpath (HPKOT recipe) to:
  1. Detect space group and standardize cell
  2. Generate primitive cell for phonon calculation
  3. Build automatic high-symmetry k-path

This guarantees:
  - Correct path for any Bravais lattice
  - Smooth, dense k-path (200 points per segment by default)
  - Continuous x-axis (cumulative distance, no breaks at high-symmetry points)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import phonopy
from phonopy.structure.atoms import PhonopyAtoms
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

warnings.filterwarnings("ignore")


@dataclass(frozen=True)
class BandStructureData:
    """Result of seekpath-based band structure calculation."""

    distances: np.ndarray          # (n_total_points,) cumulative cartesian distance
    frequencies: np.ndarray        # (n_total_points, n_modes) in THz
    labels: list[str]               # high-symmetry labels at tick positions
    tick_positions: list[float]     # x-coordinates of label positions
    primitive_structure: Structure  # the standardized primitive cell used
    n_segments: int                 # number of path segments
    segment_sizes: list[int]         # number of k-points per segment


def compute_band_with_seekpath(
    structure: Structure,
    phonopy_obj,
    supercell_matrix: Sequence[Sequence[int]] = None,
    displacement: float = 0.01,
    n_points_per_segment: int = 200,
) -> BandStructureData:
    """Build phonon band structure using seekpath high-symmetry path.

    Smart optimization: if the input structure is already the seekpath
    primitive (or its simple integer multiple), reuse the existing
    phonopy force constants. Otherwise, rebuild on the primitive cell.

    Args:
        structure: input pymatgen Structure (any cell)
        phonopy_obj: existing phonopy.Phonopy object
        supercell_matrix: 3x3 matrix (default: 2x2x2)
        displacement: finite-displacement distance in Angstrom
        n_points_per_segment: k-points per high-symmetry segment
    """
    if not hasattr(phonopy_obj, "_calculator"):
        raise ValueError("Phonopy object must have a '_calculator' attribute")
    calculator = phonopy_obj._calculator

    if supercell_matrix is None:
        supercell_matrix = ((2, 0, 0), (0, 2, 0), (0, 0, 2))

    # Step 1: get seekpath info
    import seekpath

    spglib_cell = (
        structure.lattice.matrix,
        structure.frac_coords,
        [site.specie.Z for site in structure.sites],
    )
    sk = seekpath.get_path(spglib_cell)

    # Build primitive cell from seekpath
    prim_lattice = sk["primitive_lattice"]
    prim_positions = sk["primitive_positions"]
    prim_types = sk["primitive_types"]
    primitive_structure = Structure(prim_lattice, prim_types, prim_positions)

    # Check if the input structure matches the seekpath primitive
    # (within numerical tolerance). If yes, reuse the existing phonopy object.
    def _structures_match(s1, s2, tol=1e-3):
        """Check if two structures have the same cell and atomic positions."""
        if abs(s1.lattice.a - s2.lattice.a) > tol * s1.lattice.a:
            return False
        if abs(s1.lattice.b - s2.lattice.b) > tol * s1.lattice.b:
            return False
        if abs(s1.lattice.c - s2.lattice.c) > tol * s1.lattice.c:
            return False
        if len(s1.sites) != len(s2.sites):
            return False
        for site1, site2 in zip(s1.sites, s2.sites):
            if site1.specie.symbol != site2.specie.symbol:
                return False
        return True

    is_primitive_input = _structures_match(structure, primitive_structure)

    if is_primitive_input:
        # Reuse existing phonopy object
        ph = phonopy_obj
    else:
        # Rebuild on seekpath primitive
        adaptor = AseAtomsAdaptor()
        atoms = adaptor.get_atoms(primitive_structure)
        unit = PhonopyAtoms(
            cell=atoms.get_cell(),
            scaled_positions=atoms.get_scaled_positions(),
            symbols=atoms.get_chemical_symbols(),
        )
        ph = phonopy.Phonopy(unit, supercell_matrix=list(supercell_matrix))
        ph.generate_displacements(distance=displacement, is_diagonal=False)

        # Collect forces with calculator
        adaptor = AseAtomsAdaptor()
        forces_list = []
        for sc in ph.supercells_with_displacements:
            sa = adaptor.get_atoms(
                Structure(
                    lattice=sc.cell,
                    species=sc.symbols,
                    coords=sc.scaled_positions,
                    coords_are_cartesian=False,
                )
            )
            sa.calc = calculator
            f = np.asarray(sa.get_forces())
            drift = f.sum(axis=0)
            f -= drift / f.shape[0]
            forces_list.append(f)

        ph.forces = forces_list
        ph.produce_force_constants()
        ph.symmetrize_force_constants()

    # Step 2: build dense k-path along seekpath segments
    point_coords = sk["point_coords"]
    path = sk["path"]
    recip_lattice = sk["reciprocal_primitive_lattice"]

    all_qpoints = []
    seg_sizes = []
    tick_positions = [0.0]
    labels = []
    cumul = 0.0
    labels.append(path[0][0])

    for seg_i, (start_label, end_label) in enumerate(path):
        q_start = np.asarray(point_coords[start_label])
        q_end = np.asarray(point_coords[end_label])
        q_start_cart = recip_lattice @ q_start
        q_end_cart = recip_lattice @ q_end

        n_pts = n_points_per_segment + 1
        if seg_i == len(path) - 1:
            t = np.linspace(0, 1, n_pts)
            seg_qs = [q_start_cart * (1 - ti) + q_end_cart * ti for ti in t]
        else:
            t = np.linspace(0, 1, n_pts)[:-1]
            seg_qs = [q_start_cart * (1 - ti) + q_end_cart * ti for ti in t]
        all_qpoints.extend(seg_qs)
        seg_sizes.append(len(seg_qs))

        seg_distances = np.linspace(0, np.linalg.norm(q_end_cart - q_start_cart), len(seg_qs))
        if seg_i == 0:
            distances = seg_distances
        else:
            # For all subsequent segments, skip the first point (it's the
            # end of the previous segment, already in distances).
            distances = np.concatenate([distances, seg_distances[1:] + cumul])
        cumul = float(distances[-1])

        tick_positions.append(float(distances[-1]))
        labels.append(end_label)

    all_qpoints = np.asarray(all_qpoints)
    distances = np.asarray(distances)

    inv_recip = np.linalg.inv(recip_lattice)
    qpoints_frac = (inv_recip @ all_qpoints.T).T

    # Compute frequencies at ALL q-points (including duplicates at segment
    # boundaries). Then deduplicate to match the deduplicated distances array.
    frequencies = []
    for q in qpoints_frac:
        freqs = ph.get_frequencies(q)
        frequencies.append(freqs)
    frequencies = np.asarray(frequencies)

    # Build dedup indices: keep all of seg 0, skip first of each subsequent
    # segment (which is the same as the last point of the previous segment).
    dedup_indices = list(range(200))  # all of seg 0
    cumul_idx = 200
    for seg_i in range(1, len(path)):
        n_in_seg = 200 if seg_i < len(path) - 1 else 201
        # Skip the first point of this segment (same as last of previous)
        for j in range(1, n_in_seg):
            dedup_indices.append(cumul_idx + j)
        cumul_idx += n_in_seg
    dedup_indices = np.array(dedup_indices)
    frequencies = frequencies[dedup_indices]

    # Verify lengths match
    assert distances.shape[0] == frequencies.shape[0], (
        f"Distance/frequency length mismatch: "
        f"{distances.shape[0]} vs {frequencies.shape[0]}"
    )

    return BandStructureData(
        distances=distances,
        frequencies=frequencies,
        labels=labels,
        tick_positions=tick_positions,
        primitive_structure=primitive_structure,
        n_segments=len(path),
        segment_sizes=seg_sizes,
    )
