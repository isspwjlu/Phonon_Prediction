"""Parallel batch processing: read multiple structures, compute phonons, write reports."""

from __future__ import annotations

from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

from tqdm import tqdm

from phonon_prediction.config import Config
from phonon_prediction.io import read_structure
from phonon_prediction.model import load_calculator
from phonon_prediction.output import write_report, write_summary
from phonon_prediction.phonon import build_and_compute
from phonon_prediction.properties import PhononReport, compute_all
from phonon_prediction.relax import relax_structure


def _process_one(args):
    """Process a single structure; runs in a worker process."""
    material_id, path, config_dict, output_dir_str = args
    # Reconstruct Config from dict (Config is frozen and pickle-friendly)
    config = Config(**config_dict)
    output_dir = Path(output_dir_str)

    report_path = output_dir / material_id
    report_path.mkdir(parents=True, exist_ok=True)

    try:
        structure = read_structure(path)
        calc = load_calculator(
            backend=config.backend,
            model_name=config.model_name,
            device=config.device,
        )

        # Relaxation
        try:
            relax_result = relax_structure(
                structure,
                calc,
                fmax=config.fmax,
                steps=config.steps,
                fix_symmetry=config.fix_symmetry,
                relax_cell=config.relax_cell,
            )
        except Exception as e:
            r = _make_failed_report(material_id, structure, config, "relax_failed", str(e))
            write_report(r, report_path, output_formats=config.output_formats)
            return r

        if not relax_result.converged:
            r = _make_failed_report(
                material_id, relax_result.structure, config, "relax_failed",
                "Did not converge within step limit"
            )
            r.relax_energy_eV = relax_result.energy
            write_report(r, report_path, output_formats=config.output_formats)
            return r

        # Phonon calculation
        phonopy_data = build_and_compute(
            relax_result.structure,
            calc,
            supercell_matrix=config.supercell_matrix,
            displacement=config.displacement,
            mesh=config.mesh,
        )

        report = compute_all(
            relax_result.structure,
            phonopy_data,
            relax_energy_eV=relax_result.energy,
            relax_volume_A3=float(relax_result.structure.lattice.volume),
            temperature=config.temperature,
            imaginary_threshold_K=config.imaginary_threshold_K,
        )
        report.material_id = material_id
        report.formula = str(relax_result.structure.composition.formula)
        report.supercell_matrix = list(config.supercell_matrix)
        report.mesh = list(config.mesh)
        report.displacement = config.displacement

        write_report(report, report_path, output_formats=config.output_formats)
        return report

    except Exception as e:
        try:
            s = read_structure(path)
            r = _make_failed_report(material_id, s, config, "computation_error", str(e))
        except Exception:
            r = _make_minimal_failed_report(material_id, config, "computation_error", str(e))
        write_report(r, report_path, output_formats=config.output_formats)
        return r


def _make_failed_report(material_id, structure, config, status, error):
    return PhononReport(
        material_id=material_id,
        formula=str(structure.composition.reduced_formula),
        supercell_matrix=list(config.supercell_matrix),
        mesh=list(config.mesh),
        displacement=config.displacement,
        n_atoms=len(structure),
        relax_energy_eV=0.0,
        relax_volume_A3=float(structure.lattice.volume),
        max_freq_K=0.0,
        entropy_300K_J_per_K_mol=0.0,
        free_energy_300K_kJ_per_mol=0.0,
        heat_capacity_300K_J_per_K_mol=0.0,
        avg_sound_velocity_m_per_s=0.0,
        dynamically_stable=False,
        status=status,
        error_message=error,
    )


def _make_minimal_failed_report(material_id, config, status, error):
    return PhononReport(
        material_id=material_id,
        formula=material_id,
        supercell_matrix=list(config.supercell_matrix),
        mesh=list(config.mesh),
        displacement=config.displacement,
        n_atoms=0,
        relax_energy_eV=0.0,
        relax_volume_A3=0.0,
        max_freq_K=0.0,
        entropy_300K_J_per_K_mol=0.0,
        free_energy_300K_kJ_per_mol=0.0,
        heat_capacity_300K_J_per_K_mol=0.0,
        avg_sound_velocity_m_per_s=0.0,
        dynamically_stable=False,
        status=status,
        error_message=error,
    )


def run_batch(
    structures: Sequence[tuple[str, Path]],
    config: Config,
    output_dir: Path,
    nprocs: int = 1,
) -> list:
    """Process a batch of structures, optionally in parallel.

    Parameters
    ----------
    structures : sequence of (material_id, path)
        Each entry is the ID used for the output subdirectory and the
        file path to the structure.
    config : Config
        Configuration for all calculations.
    output_dir : Path
        Root output directory; per-structure subdirs created.
    nprocs : int
        Number of worker processes. 1 = serial.

    Returns
    -------
    list of PhononReport
        One per input structure, in the same order.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_dict = asdict(config)

    args_list = [
        (mid, str(path), config_dict, str(output_dir))
        for mid, path in structures
    ]

    if nprocs <= 1:
        reports = []
        for a in tqdm(args_list, desc="Computing phonons"):
            reports.append(_process_one(a))
    else:
        with Pool(processes=nprocs) as pool:
            reports = list(
                tqdm(
                    pool.imap(_process_one, args_list),
                    total=len(args_list),
                    desc="Computing phonons",
                )
            )

    write_summary(reports, output_dir / "summary.json")
    return reports
