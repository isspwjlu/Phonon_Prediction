"""CLI integration tests."""

import json
from pathlib import Path

import pytest


def test_cli_version_flag(run_cli):
    """CLI --version prints the package version."""
    result = run_cli("--version")
    assert result.returncode == 0
    assert "0.1.0" in result.stdout


def test_cli_help(run_cli):
    """CLI --help lists the compute subcommand."""
    result = run_cli("--help")
    assert result.returncode == 0
    assert "compute" in result.stdout


def test_cli_compute_help(run_cli):
    """CLI compute --help shows all options."""
    result = run_cli("compute", "--help")
    assert result.returncode == 0
    assert "--input" in result.stdout
    assert "--output" in result.stdout
    assert "--nprocs" in result.stdout


@pytest.mark.integration
@pytest.mark.slow
def test_cli_compute_e2e_si(run_cli, examples_dir, tmp_path):
    """CLI compute on Si.cif produces a report directory."""
    out = tmp_path / "out"
    result = run_cli(
        "compute",
        "-i", str(examples_dir / "Si.cif"),
        "-o", str(out),
        "--supercell", "[[1,0,0],[0,1,0],[0,0,1]]",
        "--mesh", "5,5,5",
        "--no-plots",
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    si_dir = out / "Si"
    assert (si_dir / "report.json").exists()
    assert (out / "summary.json").exists()
