"""Helper to download all 5 model checkpoints to models/.

Run this once on a machine with network access to huggingface.co or
hf-mirror.com. The models total ~3 GB.

Models:
  - M3GNet  (~1.2 MB)   - MatGL M3GNet-PES-MatPES-PBE-2025.2
  - ORB-v3   (~2 GB)     - orbitalmaterials/orb-v3-conservative-omat
  - SevenNet (~250 MB)   - MDIL-SNU/SevenNet (7net-l3i5)
  - MatterSim(~20 MB)    - microsoft/mattersim (MatterSim-v1.0.0-5M.pth)
  - MACE     (~150 MB)   - mace-foundations/mace-mp-0 (medium variant)
"""
import os
import warnings
from huggingface_hub import snapshot_download
warnings.filterwarnings("ignore")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# (repo_id, local_subdir, allow_patterns)
TARGETS = [
    ("materialyze/M3GNet-PES-MatPES-PBE-2025.2", "M3GNet-PES-MatPES-PBE-2025.2", None),
    ("materialyze/orb-v3-conservative-omat-2025-12-12", None, ["*.pt", "*.yaml", "*.json", "*.txt"]),
    ("MDIL-SNU/SevenNet", None, ["7net-l3i5*", "*.yaml", "*.json"]),
    ("microsoft/mattersim", "MatterSim-v1.0.0-5M", None),
    ("mace-foundations/mace-mp-0", None, ["mace_mp_0b3_medium*", "*.txt"]),
]

for repo, subdir, allow_patterns in TARGETS:
    print(f"=== {repo} ===")
    try:
        kwargs = {"repo_id": repo, "local_dir": MODELS_DIR}
        if subdir:
            kwargs["local_dir_use_symlinks"] = False
        if allow_patterns:
            kwargs["allow_patterns"] = allow_patterns
        path = snapshot_download(**kwargs)
        print(f"  -> {path}")
    except Exception as e:
        print(f"  ERR: {e}")
print("\nDone.")
