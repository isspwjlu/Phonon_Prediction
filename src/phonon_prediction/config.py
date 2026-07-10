"""Configuration management: load defaults, YAML, and merge CLI overrides."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence, Tuple

import yaml


@dataclass(frozen=True)
class Config:
    """Immutable configuration for a phonon calculation run."""

    # Model selection
    backend: str = "m3gnet"   # m3gnet | orb | sevennet | mattersim | mace
    model_name: str = "M3GNet-PES-MatPES-PBE-2025.2"
    device: str = "auto"      # auto | cpu | cuda

    # Phonon calculation
    supercell_matrix: Sequence[Sequence[int]] = field(
        default_factory=lambda: [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    )
    displacement: float = 0.01  # Angstrom
    mesh: tuple[int, int, int] = (20, 20, 20)
    temperature: float = 300.0  # K

    # Geometry relaxation
    fmax: float = 0.005  # eV/Angstrom
    steps: int = 500
    fix_symmetry: bool = True
    relax_cell: bool = True

    # Stability criterion
    imaginary_threshold_K: float = -50.0  # K

    # Parallelism & output
    nprocs: int = 1
    output_formats: tuple[str, ...] = ("json", "png")

    @classmethod
    def from_yaml(cls, path: Path | None) -> "Config":
        """Load config from YAML file, falling back to defaults if path is None."""
        defaults = cls()
        if path is None:
            return defaults
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        kwargs: dict = {}
        model = data.get("model", {})
        if "backend" in model:
            kwargs["backend"] = str(model["backend"])
        if "name" in model:
            kwargs["model_name"] = model["name"]
        if "device" in model:
            kwargs["device"] = model["device"]
        ph = data.get("phonon", {})
        if "supercell_matrix" in ph:
            kwargs["supercell_matrix"] = ph["supercell_matrix"]
        if "displacement" in ph:
            kwargs["displacement"] = float(ph["displacement"])
        if "mesh" in ph:
            kwargs["mesh"] = tuple(ph["mesh"])
        if "temperature" in ph:
            kwargs["temperature"] = float(ph["temperature"])
        relax = data.get("relax", {})
        if "fmax" in relax:
            kwargs["fmax"] = float(relax["fmax"])
        if "steps" in relax:
            kwargs["steps"] = int(relax["steps"])
        if "fix_symmetry" in relax:
            kwargs["fix_symmetry"] = bool(relax["fix_symmetry"])
        if "relax_cell" in relax:
            kwargs["relax_cell"] = bool(relax["relax_cell"])
        stab = data.get("stability", {})
        if "imaginary_threshold" in stab:
            kwargs["imaginary_threshold_K"] = float(stab["imaginary_threshold"])
        par = data.get("parallel", {})
        if "nprocs" in par:
            kwargs["nprocs"] = int(par["nprocs"])
        out = data.get("output", {})
        if "formats" in out:
            kwargs["output_formats"] = tuple(out["formats"])
        return replace(defaults, **kwargs)

    def merge_cli(self, **overrides) -> "Config":
        """Return a new Config with the given keyword arguments overridden.

        Only known Config fields can be overridden; unknown keys raise TypeError.
        """
        valid = {f for f in self.__dataclass_fields__}
        for key in overrides:
            if key not in valid:
                raise TypeError(f"Unknown config field: {key!r}")
        return replace(self, **overrides)
