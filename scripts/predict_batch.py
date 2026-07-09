#!/usr/bin/env python
"""Batch phonon prediction using M3GNet (MatGL).

The M3GNet model is the universal machine learning interatomic potential evaluated
in Loew et al. (npj Comput. Mater. 2025) — the second-fastest model with
near-DFT-level phonon accuracy (Table 2 in the paper).

Model is loaded from the local cache:
    M3GNet_Phonon/models/{model.pt, model.json, state.pt}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

# Use Hugging Face mirror for any model download fallback
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
warnings.filterwarnings("ignore")

# Import from installed M3GNet_Phonon
from m3gnet_phonon.config import Config
from m3gnet_phonon.io import read_structure
from m3gnet_phonon.phonon import build_and_compute
from m3gnet_phonon.properties import PhononReport, compute_all
from m3gnet_phonon.relax import relax_structure
from m3gnet_phonon.output import write_report, write_summary

# Local M3GNet model (downloaded from hf-mirror.com/materialyze)
DEFAULT_M3GNET_MODEL = "M3GNet-PES-MatPES-PBE-2025.2"


def _make_calculator(model_name: str, device: str = "cpu"):
    """Create a MatGL M3GNet calculator in a worker process."""
    import matgl
    from matgl.ext.ase import PESCalculator
    potential = matgl.load_model(model_name, device=device)
    return PESCalculator(potential=potential, compute_stress=True)


def _process_one(args):
    """Process a single structure; runs in a worker process."""
    material_id, path, config_dict, model_name, device, output_dir_str = args
    from m3gnet_phonon.config import Config
    config = Config(**config_dict)
    output_dir = Path(output_dir_str)
    report_path = output_dir / material_id
    report_path.mkdir(parents=True, exist_ok=True)

    try:
        structure = read_structure(path)
        calc = _make_calculator(model_name, device)

        # Relaxation
        try:
            relax_result = relax_structure(
                structure, calc,
                fmax=config.fmax, steps=config.steps,
                fix_symmetry=config.fix_symmetry, relax_cell=config.relax_cell,
            )
        except Exception as e:
            r = _failed_report(material_id, structure, config, "relax_failed", str(e))
            write_report(r, report_path, output_formats=config.output_formats)
            return r

        if not relax_result.converged:
            r = _failed_report(material_id, relax_result.structure, config,
                                "relax_failed",
                                f"Strategy: {getattr(relax_result, 'strategy', 'unknown')}, "
                                f"Did not converge within step limit")
            r.relax_energy_eV = relax_result.energy
            write_report(r, report_path, output_formats=config.output_formats)
            return r

        # Phonon calculation
        phonopy_data = build_and_compute(
            relax_result.structure, calc,
            supercell_matrix=config.supercell_matrix,
            displacement=config.displacement, mesh=config.mesh,
        )
        report = compute_all(
            relax_result.structure, phonopy_data,
            relax_energy_eV=relax_result.energy,
            relax_volume_A3=float(relax_result.structure.lattice.volume),
            temperature=config.temperature,
            imaginary_threshold_K=config.imaginary_threshold_K,
        )
        report.material_id = material_id
        report.formula = str(relax_result.structure.composition.formula)
        report.supercell_matrix = [list(r) for r in config.supercell_matrix]
        report.mesh = list(config.mesh)
        report.displacement = config.displacement
        write_report(report, report_path, output_formats=config.output_formats)
        return report

    except Exception as e:
        try:
            s = read_structure(path)
            r = _failed_report(material_id, s, config, "computation_error", str(e))
        except Exception:
            r = _minimal_failed_report(material_id, config, "computation_error", str(e))
        write_report(r, report_path, output_formats=config.output_formats)
        return r


def _failed_report(material_id, structure, config, status, error):
    return PhononReport(
        material_id=material_id,
        formula=str(structure.composition.reduced_formula),
        supercell_matrix=[list(r) for r in config.supercell_matrix],
        mesh=list(config.mesh),
        displacement=config.displacement,
        n_atoms=len(structure),
        relax_energy_eV=0.0,
        relax_volume_A3=float(structure.lattice.volume),
        max_freq_K=0.0, entropy_300K_J_per_K_mol=0.0,
        free_energy_300K_kJ_per_mol=0.0, heat_capacity_300K_J_per_K_mol=0.0,
        avg_sound_velocity_m_per_s=0.0, dynamically_stable=False,
        status=status, error_message=error,
    )


def _minimal_failed_report(material_id, config, status, error):
    return PhononReport(
        material_id=material_id, formula=material_id,
        supercell_matrix=[list(r) for r in config.supercell_matrix],
        mesh=list(config.mesh), displacement=config.displacement,
        n_atoms=0, relax_energy_eV=0.0, relax_volume_A3=0.0,
        max_freq_K=0.0, entropy_300K_J_per_K_mol=0.0,
        free_energy_300K_kJ_per_mol=0.0, heat_capacity_300K_J_per_K_mol=0.0,
        avg_sound_velocity_m_per_s=0.0, dynamically_stable=False,
        status=status, error_message=error,
    )


def main():
    parser = argparse.ArgumentParser(description="Batch phonon prediction using M3GNet (MatGL)")
    parser.add_argument("--input", required=True, help="Input dir containing CIF files")
    parser.add_argument("--output", required=True, help="Output dir for JSON reports")
    parser.add_argument("--model", default=DEFAULT_M3GNET_MODEL,
                        help=f"MatGL M3GNet model name (default: {DEFAULT_M3GNET_MODEL})")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                        help="Device (default: cpu)")
    parser.add_argument("--nprocs", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--mesh", default="15,15,15", help="q-mesh")
    parser.add_argument("--displacement", type=float, default=0.01)
    parser.add_argument("--fmax", type=float, default=0.005)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--no-relax", action="store_true", help="Skip geometry relaxation")
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG generation")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N structures (for testing)")
    args = parser.parse_args()

    # Build config
    config = Config(
        model_name=args.model,
        supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        displacement=args.displacement,
        mesh=tuple(int(x) for x in args.mesh.split(",")),
        fmax=args.fmax,
        steps=args.steps,
        relax_cell=not args.no_relax,
        output_formats=("json",) if args.no_plots else ("json", "png"),
    )

    # Discover inputs
    input_dir = Path(args.input)
    cif_files = sorted(input_dir.rglob("*.cif"))
    if args.limit:
        cif_files = cif_files[:args.limit]
    if not cif_files:
        print(f"No .cif files found in {input_dir}")
        sys.exit(1)
    print(f"Found {len(cif_files)} CIF files in {input_dir}")

    # Output dir
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_dir}")
    print(f"Model:  {args.model} (device={args.device})")
    print(f"Config: mesh={config.mesh}, supercell={config.supercell_matrix}, "
          f"fmax={config.fmax}, steps={config.steps}")

    # Build args
    config_dict = asdict(config)
    work_items = [
        (p.stem, str(p), config_dict, args.model, args.device, str(output_dir))
        for p in cif_files
    ]

    # Run
    t0 = time.time()
    if args.nprocs <= 1:
        reports = []
        for item in tqdm(work_items, desc="Phonon prediction"):
            reports.append(_process_one(item))
    else:
        with Pool(processes=args.nprocs) as pool:
            reports = list(
                tqdm(pool.imap(_process_one, work_items), total=len(work_items),
                     desc="Phonon prediction (parallel)")
            )

    # Summary
    write_summary(reports, output_dir / "summary.json")
    elapsed = time.time() - t0

    # Print summary
    n_success = sum(1 for r in reports if r.status == "success")
    n_relax = sum(1 for r in reports if r.status == "relax_failed")
    n_err = sum(1 for r in reports if r.status == "computation_error")
    n_unstable = sum(1 for r in reports
                      if r.status == "success" and not r.dynamically_stable)
    print()
    print(f"=== Done in {elapsed:.1f}s ===")
    print(f"  Total: {len(reports)}")
    print(f"  Success: {n_success} ({n_success*100//len(reports)}%)")
    print(f"  Relaxation failed: {n_relax}")
    print(f"  Computation error: {n_err}")
    print(f"  Dynamically unstable: {n_unstable}")
    print(f"  Avg time per structure: {elapsed/len(reports):.1f}s")


if __name__ == "__main__":
    from tqdm import tqdm
    main()
