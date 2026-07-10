"""Universal ML interatomic potential loaders (multi-backend).

Supports 5 MLIP backends for phonon calculations:
  - M3GNet  (MatGL, PBE 2025)
  - ORB-v3  (Orbital Materials)
  - SevenNet (MDIL-SNU)
  - MatterSim (Microsoft)
  - MACE    (ACEsuit)

All backends are loaded lazily to avoid hard dependencies on packages the
user does not need. To use a particular backend, install its package:
    pip install matgl        # M3GNet
    pip install orb-models   # ORB-v3
    pip install sevennet      # SevenNet
    pip install mattersim     # MatterSim
    pip install mace-torch    # MACE
"""

from __future__ import annotations

import os
import warnings
from functools import lru_cache
from typing import Any, Dict, Tuple

# Reduce noise from the various ML backends
warnings.filterwarnings("ignore")

# Disable TorchDynamo JIT (requires MSVC, fails on Windows for MLIP models)
import torch
torch._dynamo.config.suppress_errors = True
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


# ---------- Per-backend loader functions ----------

def _load_m3gnet(model_name: str, device: str) -> Any:
    """Load M3GNet via MatGL."""
    import matgl
    from matgl.ext.ase import PESCalculator
    potential = matgl.load_model(model_name, device=device)
    return PESCalculator(potential=potential, compute_stress=True)


def _load_orb(model_name: str, device: str) -> Any:
    """Load ORB-v3 (Orbital Materials)."""
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.calculator import ORBCalculator

    # Map short alias to full model name
    orb_map = {
        "orb-v3-conservative-omat": "orb_v3_conservative_inf_omat",
        "orb-v3-direct-omat": "orb_v3_direct_inf_omat",
        "orb-v3-conservative-omol": "orb_v3_conservative_omol",
        "orb-v3-direct-omol": "orb_v3_direct_omol",
    }
    full_name = orb_map.get(model_name, model_name)
    orbff = getattr(pretrained, full_name)(
        device=device,
        precision="float32-high" if device == "cuda" else "float32-high",
    )
    # ORBCalculator takes the full model, not a head
    return ORBCalculator(model=orbff, device=device)


def _load_sevennet(model_name: str, device: str) -> Any:
    """Load SevenNet (MDIL-SNU)."""
    # The package is named 'sevenn' on PyPI; import path is 'sevenn.calculator'.
    from sevenn.calculator import SevenNetCalculator
    return SevenNetCalculator(model=model_name, device=device)


def _load_mattersim(model_name: str, device: str) -> Any:
    """Load MatterSim (Microsoft)."""
    from mattersim.forcefield import MatterSimCalculator
    return MatterSimCalculator(load_path=model_name, device=device)


def _load_mace(model_name: str, device: str) -> Any:
    """Load MACE (ACEsuit)."""
    from mace.calculators import MACECalculator, mace_mp
    # If user gave a mace_mp preset (small/medium/large), use it
    if model_name in {"small", "medium", "large", "mace_mp_b3", "mace_mp_b0"}:
        return mace_mp(model=model_name, device=device, default_dtype="float64")
    # Else assume it's a path to a local checkpoint
    return MACECalculator(model_path=model_name, device=device)


# ---------- Backend registry ----------

BACKENDS: Dict[str, Tuple[str, Any]] = {
    # backend_name: (default_model, loader_function)
    "m3gnet": (
        "M3GNet-PES-MatPES-PBE-2025.2",
        _load_m3gnet,
    ),
    "orb": (
        "orb-v3-conservative-omat",
        _load_orb,
    ),
    "sevennet": (
        "7net-l3i5",
        _load_sevennet,
    ),
    "mattersim": (
        "MatterSim-v1.0.0-5M.pth",
        _load_mattersim,
    ),
    "mace": (
        "medium",
        _load_mace,
    ),
}


def list_backends() -> list[str]:
    """Return the list of supported backend names."""
    return list(BACKENDS.keys())


def default_models() -> Dict[str, str]:
    """Return the {backend: default_model_name} mapping."""
    return {b: m for b, (m, _) in BACKENDS.items()}


# ---------- Public loader ----------

@lru_cache(maxsize=16)
def load_calculator(
    backend: str = "m3gnet",
    model_name: str | None = None,
    device: str = "auto",
) -> Any:
    """Load a universal MLIP calculator (lazy backend dispatch).

    Parameters
    ----------
    backend : str
        One of 'm3gnet', 'orb', 'sevennet', 'mattersim', 'mace'.
    model_name : str | None
        Specific model name (e.g. 'medium' for MACE, '7net-l3i5' for SevenNet).
        If None, uses the backend default.
    device : str
        'auto' (CUDA if available, else CPU), 'cpu', or 'cuda'.

    Returns
    -------
    An ASE Calculator with energy / forces / stress.
    """
    if backend not in BACKENDS:
        raise ValueError(
            f"Unknown backend '{backend}'. "
            f"Available: {list_backends()}"
        )

    default_name, loader = BACKENDS[backend]
    if model_name is None:
        model_name = default_name

    # Auto device selection
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    return loader(model_name, device)
