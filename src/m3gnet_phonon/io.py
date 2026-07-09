"""Input parsing: read crystal structures from various file formats."""

from __future__ import annotations

from pathlib import Path

from pymatgen.core import Structure


class UnsupportedFormatError(ValueError):
    """Raised when an input file has an unsupported format."""


_SUPPORTED_SUFFIXES = {".cif", ".vasp", ".poscar", ".json", ".xsf", ".extxyz", ".xyz"}

# Conventional VASP filenames that may not have an extension
_VASP_BASENAMES = {"POSCAR", "CONTCAR"}


def read_structure(path: str | Path) -> Structure:
    """Read a crystal structure from a file.

    Supported formats: .cif, .vasp, .poscar, .json, .xsf, .extxyz, .xyz, POSCAR/CONTCAR.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Structure file not found: {p}")

    suffix = p.suffix.lower()
    basename = p.name.upper()

    if basename in _VASP_BASENAMES or suffix in {".vasp", ".poscar"} or p.name == "POSCAR":
        return Structure.from_file(p)  # pymatgen auto-detects from extension
    if suffix == ".cif":
        return Structure.from_file(p)  # pymatgen auto-detects from extension
    if suffix == ".json":
        return Structure.from_file(p)  # pymatgen auto-detects from extension
    if suffix in {".xsf", ".extxyz", ".xyz"}:
        from pymatgen.io.ase import AseAtomsAdaptor
        from ase.io import read as ase_read
        atoms = ase_read(p)
        return AseAtomsAdaptor.get_structure(atoms)

    raise UnsupportedFormatError(
        f"Unsupported structure file format: {p.name}. "
        f"Supported: {sorted(_SUPPORTED_SUFFIXES | _VASP_BASENAMES)}"
    )


def discover_inputs(path: str | Path) -> list[Path]:
    """Discover structure input paths.

    If path is a file, return [path]. If path is a directory, return all
    CIF / POSCAR / CONTCAR / supported files in it (recursive, non-hidden).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    if p.is_file():
        return [p]

    found: list[Path] = []
    for f in sorted(p.rglob("*")):
        if f.is_file() and not any(part.startswith(".") for part in f.parts):
            if f.suffix.lower() in _SUPPORTED_SUFFIXES:
                found.append(f)
            elif f.name.upper() in _VASP_BASENAMES:
                found.append(f)
    if not found:
        raise FileNotFoundError(f"No structure files found in directory: {p}")
    return found
