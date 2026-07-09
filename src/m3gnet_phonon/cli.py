"""Command-line interface for m3gnet-phonon."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from m3gnet_phonon import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="m3gnet-phonon",
        description="Phonon property calculations using MatGL M3GNet universal MLIP.",
    )
    parser.add_argument(
        "--version", action="version", version=f"m3gnet-phonon {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_compute = sub.add_parser(
        "compute",
        help="Compute phonon properties for one or more structures.",
    )
    p_compute.add_argument(
        "--input", "-i", required=True, help="Path to a structure file or directory."
    )
    p_compute.add_argument(
        "--output",
        "-o",
        default="./m3gnet_phonon_out",
        help="Output directory (default: ./m3gnet_phonon_out).",
    )
    p_compute.add_argument(
        "--config",
        "-c",
        default=None,
        help="Path to a YAML config file overriding defaults.",
    )
    p_compute.add_argument(
        "--nprocs",
        "-j",
        type=int,
        default=None,
        help="Number of parallel worker processes (default: 1).",
    )
    p_compute.add_argument(
        "--supercell",
        default=None,
        help="Supercell matrix as JSON, e.g. '[[2,0,0],[0,2,0],[0,0,2]]'.",
    )
    p_compute.add_argument(
        "--displacement",
        type=float,
        default=None,
        help="Finite displacement in Angstrom (default: 0.01).",
    )
    p_compute.add_argument(
        "--mesh",
        default=None,
        help="q-mesh as comma-separated integers, e.g. '20,20,20'.",
    )
    p_compute.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Temperature in K for thermal properties (default: 300).",
    )
    p_compute.add_argument(
        "--no-relax", action="store_true", help="Skip geometry relaxation."
    )
    p_compute.add_argument(
        "--no-plots", action="store_true", help="Skip PNG plot generation."
    )
    p_compute.add_argument(
        "--model-name",
        default=None,
        help="MatGL M3GNet model name (default: M3GNet-PES-MatPES-PBE-2025.2).",
    )
    p_compute.set_defaults(func=cmd_compute)
    return parser


def _parse_supercell(s: str) -> list[list[int]]:
    return json.loads(s)


def _parse_mesh(s: str) -> tuple[int, int, int]:
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("mesh must be three integers")
    return tuple(parts)  # type: ignore[return-value]


def cmd_compute(args: argparse.Namespace) -> int:
    """Run the compute command on one or more structures."""
    from m3gnet_phonon.config import Config
    from m3gnet_phonon.io import discover_inputs
    from m3gnet_phonon.parallel import run_batch

    config = Config.from_yaml(Path(args.config) if args.config else None)
    overrides: dict = {}
    if args.nprocs is not None:
        overrides["nprocs"] = args.nprocs
    if args.supercell is not None:
        overrides["supercell_matrix"] = _parse_supercell(args.supercell)
    if args.displacement is not None:
        overrides["displacement"] = args.displacement
    if args.mesh is not None:
        overrides["mesh"] = _parse_mesh(args.mesh)
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
    if args.model_name is not None:
        overrides["model_name"] = args.model_name
    if args.no_relax:
        overrides["relax_cell"] = False
    if args.no_plots:
        overrides["output_formats"] = ("json",)
    config = config.merge_cli(**overrides)

    paths = discover_inputs(args.input)
    # Derive material_id from filename stem
    structures = []
    for p in paths:
        mid = p.stem if p.suffix else p.name
        structures.append((mid, p))

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    reports = run_batch(structures, config, output_dir=output_dir, nprocs=config.nprocs)

    n_success = sum(1 for r in reports if r.status == "success")
    n_unstable = sum(
        1 for r in reports if r.status == "success" and not r.dynamically_stable
    )
    print(
        f"Done. {n_success}/{len(reports)} succeeded; {n_unstable} dynamically unstable."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the m3gnet-phonon CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
