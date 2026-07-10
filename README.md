# Phonon_Prediction

[English](#english) | [中文](#中文)

---

<a name="english"></a>

## English

Phonon property calculations using **5 universal machine learning interatomic potentials (MLIPs)**.

| Backend | Default Model | Size | Reference |
|---------|---------------|------|-----------|
| **M3GNet** | M3GNet-PES-MatPES-PBE-2025.2 | 1.2 MB | [Chen & Ong 2022, *Nat. Comput. Sci.* 2, 718](https://doi.org/10.1038/s43588-022-00349-3) |
| **ORB v3** | orb-v3-conservative-inf-omat | 102 MB | [Rhodes et al. 2025, arXiv:2410.22570](https://arxiv.org/abs/2410.22570) |
| **SevenNet** | 7net-l3i5 | 1.2 MB | [Park et al. 2024, *Nat. Commun.* 15](https://doi.org/10.1038/s41467-024-54508-x) |
| **MatterSim** | MatterSim-v1.0.0-5M.pth | 20 MB | [Yang et al. 2024, arXiv:2405.04967](https://arxiv.org/abs/2405.04967) |
| **MACE** | medium (MACE-MP-0b3) | 150 MB | [Batatia et al. 2023, arXiv:2206.07697](https://arxiv.org/abs/2206.07697) |

All backends compute **9 phonon indicators** per structure: max frequency, vibrational entropy, Helmholtz free energy, heat capacity, DOS, average sound velocity, dynamical stability, band structure, force constants.

### Validation (20 materials x 3 backends)

| Backend | Test result | Time | Matbench rank |
|---------|------------|------|---------------|
| M3GNet | 20/20 | 115s | #40 |
| ORB v3 | 20/20 | 208s | #11 |
| SevenNet | 20/20 | 311s | #33 |

### Quick Start

```bash
git clone https://github.com/isspwjlu/Phonon_Prediction.git
cd Phonon_Prediction
pip install -e .

pip install matgl orb-models sevennet mattersim mace-torch

python -m src.cli compute -i examples/Si.cif -o ./out
python scripts/predict_batch.py -i ./materials/ -o ./results -j 4
```

### CLI

```
python -m src.cli compute [options]

-i, --input PATH         Structure file or directory
-o, --output DIR        Output directory
--backend {m3gnet,orb,sevennet,mattersim,mace}  (default: m3gnet)
--model NAME            Override default model
--device {cpu,cuda}     Device
-j, --nprocs N          Parallel workers
--mesh N,N,N             q-mesh
--displacement ANG      Finite displacement
--fmax EV/Ang            Relaxation convergence
--steps N               Max relaxation steps
--no-relax              Skip geometry relaxation
--no-plots              Skip PNG plot generation
```

### Output

For each structure: `report.json`, `phonon_dos.png`, `phonon_band.png`, `thermal.png`.

### Citation

```bibtex
@article{Loew2025UMIPs, title={Universal machine learning interatomic potentials are ready for phonons}, author={Loew, A. and Sun, D. and Wang, H.-C. and Botti, S. and Marques, M. A. L.}, journal={npj Comput. Mater.}, volume={11}, pages={178}, year={2025}, doi={10.1038/s41524-025-01650-1}}
```

### License

MIT

---

<a name="中文"></a>

## 中文

使用 5 个通用机器学习原子间势进行声子性质计算。

| 后端 | 默认模型 | 大小 |
|------|---------|------|
| M3GNet | M3GNet-PES-MatPES-PBE-2025.2 | 1.2 MB |
| ORB v3 | orb-v3-conservative-inf-omat | 102 MB |
| SevenNet | 7net-l3i5 | 1.2 MB |
| MatterSim | MatterSim-v1.0.0-5M.pth | 20 MB |
| MACE | medium (MACE-MP-0b3) | 150 MB |

### 实测验证（20 个材料 x 3 个后端）

| 后端 | 结果 | 耗时 |
|------|------|------|
| M3GNet | 20/20 | 115s |
| ORB v3 | 20/20 | 208s |
| SevenNet | 20/20 | 311s |

### 许可

MIT
