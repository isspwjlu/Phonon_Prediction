"""MatGL M3GNet universal ML interatomic potential loader."""

from __future__ import annotations

from functools import lru_cache
from typing import Any


def _load_matgl_calculator(model_name: str, device: str) -> Any:
    """Internal: actually load MatGL M3GNet model as ASE PESCalculator."""
    import matgl
    from matgl.ext.ase import PESCalculator

    potential = matgl.load_model(model_name, device=device)
    return PESCalculator(potential=potential, compute_stress=True)


@lru_cache(maxsize=4)
def load_calculator(
    model_name: str = "M3GNet-MP-2021.2.8-PES",
    device: str = "auto",
) -> Any:
    """Load a MatGL M3GNet pretrained model as an ASE Calculator.

    Results are cached: subsequent calls with the same arguments return the
    same calculator instance.

    Parameters
    ----------
    model_name : str
        One of the MatGL pretrained model names. Default
        ``"M3GNet-MP-2021.2.8-PES"`` is the M3GNet trained on Materials Project
        forces (MPF.2021.2.8).
    device : str
        ``"auto"`` selects CUDA if available, else CPU. ``"cpu"`` and ``"cuda"``
        force the device.

    Returns
    -------
    ase.calculators.calculator.Calculator
        ASE Calculator implementing energy, forces, and stress.
    """
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    return _load_matgl_calculator(model_name, device)
