# M3GNet_Phonon

Compute phonon properties for crystals using the [MatGL](https://github.com/materialsvirtuallab/matgl) implementation of the [M3GNet](https://doi.org/10.1038/s43588-022-00349-3) universal machine learning interatomic potential.

Companion tool to: Loew et al., "Universal machine learning interatomic potentials are ready for phonons", *npj Comput. Mater.* **11**:178 (2025), [DOI: 10.1038/s41524-025-01650-1](https://doi.org/10.1038/s41524-025-01650-1).

## Features

- 9 phonon properties per structure: max frequency, entropy, Helmholtz free energy, heat capacity, DOS, average sound velocity, dynamical stability, band structure, force constants
- Batch processing of multiple structures with `multiprocessing.Pool` parallelism
- JSON + PNG reports (one subdirectory per structure)
- Reproducible defaults aligned with the benchmark paper (2×2×2 supercell, 0.01 Å displacement, 20×20×20 q-mesh)
- Pluggable configuration via YAML or CLI flags

## Installation

```bash
pip install -e .
```

Python 3.10+ is required. The first calculation will download the MatGL M3GNet weights (~50 MB) from Hugging Face to `~/.matgl/`.

**Note**: Some environments (firewalled networks) cannot reach `huggingface.co`. In that case, set `HF_HUB_OFFLINE=1` after manually placing the model file in `~/.cache/matgl/`, or pre-download via `huggingface-cli download materialyze/M3GNet-MP-2021.2.8-PES`.

## CLI usage

```bash
# Single structure
m3gnet-phonon compute -i examples/Si.cif -o ./out

# Directory of structures, 4 parallel workers
m3gnet-phonon compute -i ./structures/ -o ./out --nprocs 4

# Custom configuration
m3gnet-phonon compute -i Si.cif -o ./out --config my_config.yaml

# Skip relaxation or plots
m3gnet-phonon compute -i Si.cif -o ./out --no-relax --no-plots
```

## Configuration

Default values live in `configs/default.yaml`. Override via CLI flags or by passing `--config path/to/your.yaml`. See `configs/default.yaml` for all options.

## Python API

```python
from m3gnet_phonon.model import load_calculator
from m3gnet_phonon.relax import relax_structure
from m3gnet_phonon.phonon import build_and_compute
from m3gnet_phonon.properties import compute_all
from pymatgen.core import Structure

struct = Structure.from_file("Si.cif")
calc = load_calculator()  # M3GNet-MP-2021.2.8-PES on auto device
relaxed = relax_structure(struct, calc, fmax=0.005)
data = build_and_compute(relaxed.structure, calc, mesh=(20, 20, 20))
report = compute_all(
    relaxed.structure, data,
    relax_energy_eV=relaxed.energy,
    relax_volume_A3=relaxed.structure.lattice.volume,
)
print(f"Max frequency: {report.max_freq_K:.1f} K")
print(f"Dynamically stable: {report.dynamically_stable}")
```

## Tests

```bash
pytest                    # all tests (slow ones require model download)
pytest -m "not slow"      # only fast unit tests (~3 seconds)
```

By default, tests that require downloading M3GNet from Hugging Face are auto-skipped if `huggingface.co` is unreachable (e.g., in firewalled environments). This allows the full unit-test suite to run anywhere; only the `@pytest.mark.slow` integration tests are gated by network.

## Project layout

```
M3GNet_Phonon/
├── src/m3gnet_phonon/
│   ├── __init__.py
│   ├── __main__.py          # python -m m3gnet_phonon entry
│   ├── cli.py               # argparse CLI
│   ├── config.py            # Config dataclass + YAML loading
│   ├── io.py                # structure file parsing
│   ├── model.py             # MatGL M3GNet loader
│   ├── relax.py             # geometry relaxation
│   ├── phonon.py            # Phonopy force constants
│   ├── properties.py        # 9 phonon indicators
│   ├── output.py            # JSON + PNG report writing
│   └── parallel.py          # multiprocessing batch runner
├── tests/
│   ├── unit/                # fast unit tests (run by default)
│   └── integration/         # slow CLI / batch tests (auto-skip if no network)
├── configs/default.yaml
├── examples/                # Si.cif, NaCl.cif
└── pyproject.toml
```

## Citation

If you use this software, please cite:

- Chen, C. & Ong, S. P. *A universal graph deep learning interatomic potential for the periodic table.* Nature Computational Science 2, 718–728 (2022). DOI: [10.1038/s43588-022-00349-3](https://doi.org/10.1038/s43588-022-00349-3)
- Loew, A. et al. *Universal machine learning interatomic potentials are ready for phonons.* npj Computational Materials 11:178 (2025). DOI: [10.1038/s41524-025-01650-1](https://doi.org/10.1038/s41524-025-01650-1)
- Togo, A. *First-principles phonon calculations with Phonopy and Phono3py.* J. Phys. Soc. Jpn. 92, 012001 (2023). DOI: [10.7566/JPSJ.92.012001](https://doi.org/10.7566/JPSJ.92.012001)

## License

MIT
