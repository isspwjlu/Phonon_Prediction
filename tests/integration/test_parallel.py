"""Integration tests for parallel batch processing (slow)."""

from pathlib import Path

import pytest

from phonon_prediction.config import Config
from phonon_prediction.parallel import run_batch


@pytest.mark.integration
@pytest.mark.slow
def test_run_batch_serial_produces_reports(examples_dir: Path, tmp_path: Path):
    """run_batch with nprocs=1 produces a report for each input."""
    config = Config.from_yaml(None).merge_cli(
        supercell_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        mesh=(5, 5, 5),
        steps=20,
        fmax=0.05,
    )
    structures = [("Si", examples_dir / "Si.cif")]
    reports = run_batch(structures, config, output_dir=tmp_path, nprocs=1)
    assert len(reports) == 1
    assert reports[0].status in {"success", "relax_failed", "computation_error"}
    assert (tmp_path / "summary.json").exists()
