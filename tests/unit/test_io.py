"""Unit tests for io module."""

from pathlib import Path

import pytest
from pymatgen.core import Structure, Lattice

from phonon_prediction.io import read_structure, discover_inputs, UnsupportedFormatError


def test_read_structure_cif(examples_dir: Path):
    """read_structure parses Si.cif into a pymatgen Structure."""
    s = read_structure(examples_dir / "Si.cif")
    assert isinstance(s, Structure)
    assert s.composition.reduced_formula == "Si"
    assert abs(s.lattice.a - 5.4309) < 1e-3


def test_read_structure_nacl(examples_dir: Path):
    """read_structure parses NaCl.cif correctly."""
    s = read_structure(examples_dir / "NaCl.cif")
    assert isinstance(s, Structure)
    assert s.composition.reduced_formula == "NaCl"
    assert abs(s.lattice.a - 5.6204) < 1e-3


def test_read_structure_nonexistent(tmp_path: Path):
    """read_structure raises FileNotFoundError for missing file."""
    with pytest.raises(FileNotFoundError):
        read_structure(tmp_path / "missing.cif")


def test_read_structure_unsupported_format(tmp_path: Path):
    """read_structure raises UnsupportedFormatError for .txt files."""
    bad = tmp_path / "weird.txt"
    bad.write_text("hello")
    with pytest.raises(UnsupportedFormatError):
        read_structure(bad)


def test_discover_inputs_single_file(examples_dir: Path):
    """discover_inputs returns the file itself when given a single file."""
    paths = discover_inputs(examples_dir / "Si.cif")
    assert paths == [examples_dir / "Si.cif"]


def test_discover_inputs_directory(examples_dir: Path):
    """discover_inputs returns all .cif and POSCAR files in a directory."""
    paths = discover_inputs(examples_dir)
    names = sorted(p.name for p in paths)
    assert "Si.cif" in names
    assert "NaCl.cif" in names
