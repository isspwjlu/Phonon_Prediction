"""Unit tests for output module."""

import json
from pathlib import Path

import numpy as np
import pytest

from phonon_prediction.properties import PhononReport
from phonon_prediction.output import write_report, write_summary


def _make_report(mid: str = "Si") -> PhononReport:
    return PhononReport(
        material_id=mid,
        formula=mid,
        supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        mesh=[10, 10, 10],
        displacement=0.01,
        n_atoms=2,
        relax_energy_eV=-12.34,
        relax_volume_A3=160.2,
        max_freq_K=580.0,
        entropy_300K_J_per_K_mol=10.0,
        free_energy_300K_kJ_per_mol=-5.0,
        heat_capacity_300K_J_per_K_mol=20.0,
        avg_sound_velocity_m_per_s=4500.0,
        dynamically_stable=True,
        phonon_dos={"frequencies_THz": [[[1.0, 2.0, 3.0, 4.0, 5.0]]]},
        phonon_band={"distances": [[0, 1, 2]], "frequencies": [[[0, 1, 2], [1, 2, 3]]]},
        force_constants_summary={"shape": [16, 16, 3, 3], "norm": 8.4},
        calculation_time_s=12.3,
        status="success",
    )


def test_write_report_creates_json(tmp_path: Path):
    """write_report writes a valid JSON file with all fields."""
    r = _make_report()
    out = tmp_path / "Si"
    write_report(r, out, output_formats=["json"])
    json_path = out / "report.json"
    assert json_path.exists()
    data = json.loads(json_path.read_text())
    assert data["material_id"] == "Si"
    assert data["max_freq_K"] == 580.0
    assert data["dynamically_stable"] is True


def test_write_report_creates_png_plots(tmp_path: Path):
    """write_report with png format creates dos/band/thermal PNGs."""
    r = _make_report()
    out = tmp_path / "Si"
    write_report(r, out, output_formats=["png"])
    assert (out / "phonon_dos.png").exists()
    assert (out / "phonon_band.png").exists()
    assert (out / "thermal.png").exists()


def test_write_summary_aggregates_reports(tmp_path: Path):
    """write_summary writes a summary.json with all report summaries."""
    r1 = _make_report("Si")
    r2 = _make_report("NaCl")
    out = tmp_path / "summary.json"
    write_summary([r1, r2], out)
    assert out.exists()
    data = json.loads(out.read_text())
    assert len(data["reports"]) == 2
    assert data["reports"][0]["material_id"] == "Si"
    assert data["reports"][1]["material_id"] == "NaCl"
    assert data["n_structures"] == 2
    assert data["n_success"] == 2
