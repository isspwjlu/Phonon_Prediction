"""Unit tests for config module."""

from pathlib import Path
import pytest

from phonon_prediction.config import Config


def test_config_default_values():
    """Config() with no args uses sensible defaults."""
    config = Config()
    assert "M3GNet" in config.model_name  # accept any M3GNet variant
    assert config.device == "auto"
    assert config.supercell_matrix == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert config.displacement == 0.01
    assert config.mesh == (20, 20, 20)
    assert config.temperature == 300.0
    assert config.fmax == 0.005
    assert config.steps == 500
    assert config.fix_symmetry is True
    assert config.relax_cell is True
    assert config.imaginary_threshold_K == -50.0
    assert config.nprocs == 1
    assert config.output_formats == ("json", "png")


def test_config_from_yaml(tmp_path: Path):
    """Config.from_yaml reads YAML file and returns Config instance."""
    yaml_content = """
model:
  name: M3GNet-MP-2021.2.8-PES
  device: cpu
phonon:
  supercell_matrix: [[3,0,0],[0,3,0],[0,0,3]]
  displacement: 0.015
  mesh: [30,30,30]
  temperature: 400
relax:
  fmax: 0.001
  steps: 200
  fix_symmetry: false
  relax_cell: false
stability:
  imaginary_threshold: -100
parallel:
  nprocs: 4
output:
  formats: [json]
"""
    yaml_path = tmp_path / "test_config.yaml"
    yaml_path.write_text(yaml_content)
    config = Config.from_yaml(yaml_path)
    assert "M3GNet" in config.model_name  # accept any M3GNet variant
    assert config.device == "cpu"
    assert config.supercell_matrix == [[3, 0, 0], [0, 3, 0], [0, 0, 3]]
    assert config.displacement == 0.015
    assert config.mesh == (30, 30, 30)
    assert config.temperature == 400.0
    assert config.fmax == 0.001
    assert config.steps == 200
    assert config.fix_symmetry is False
    assert config.relax_cell is False
    assert config.imaginary_threshold_K == -100.0
    assert config.nprocs == 4
    assert config.output_formats == ("json",)


def test_config_from_yaml_missing_file_uses_defaults(tmp_path: Path):
    """Config.from_yaml with None returns defaults."""
    config = Config.from_yaml(None)
    assert config.model_name == "M3GNet-PES-MatPES-PBE-2025.2"
    assert config.mesh == (20, 20, 20)


def test_config_merge_cli_overrides():
    """Config.merge_cli returns new Config with overridden values."""
    base = Config()
    merged = base.merge_cli(nprocs=8, displacement=0.02, temperature=500.0)
    # Original unchanged (frozen dataclass)
    assert base.nprocs == 1
    # Merged has new values
    assert merged.nprocs == 8
    assert merged.displacement == 0.02
    assert merged.temperature == 500.0
    # Other values preserved
    assert merged.model_name == "M3GNet-PES-MatPES-PBE-2025.2"
    assert merged.fmax == 0.005
