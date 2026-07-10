# M3GNet_Phonon

[English](#english) | [中文](#中文)

---

<a name="english"></a>

## English

Compute phonon properties for crystals using the [MatGL](https://github.com/materialsvirtuallab/matgl) implementation of the [M3GNet](https://doi.org/10.1038/s43588-022-00349-3) universal machine learning interatomic potential.

Companion tool to: **Loew et al., "Universal machine learning interatomic potentials are ready for phonons"**, *npj Comput. Mater.* **11**:178 (2025), [DOI: 10.1038/s41524-025-01650-1](https://doi.org/10.1038/s41524-025-01650-1).

### Features

- **9 phonon properties** per structure: max frequency, entropy, Helmholtz free energy, heat capacity, DOS, average sound velocity, dynamical stability, band structure, force constants
- **seekpath (HPKOT) auto q-path** with high-symmetry labels (Γ/X/M/K/A/L/H) and smooth 200-points-per-segment curves
- **Multi-strategy relaxation**: FIRE+sym → BFGS+sym → FIRE+nosym → FIRE+ions (4-strategy cascade)
- **Batch processing** with `multiprocessing.Pool` parallelism (164 structures in ~10 minutes)
- **JSON + PNG reports** for every structure (3 publication-quality figures each)
- **Reproducible defaults** aligned with the benchmark paper

### Quick Start

```bash
git clone https://github.com/<your-username>/M3GNet_Phonon.git
cd M3GNet_Phonon
pip install -e .

# Single structure
m3gnet-phonon compute -i examples/Si.cif -o ./out

# Batch with 4 parallel workers
m3gnet-phonon compute -i ./structures/ -o ./out -j 4
```

### Python API

```python
from m3gnet_phonon.io import read_structure
from m3gnet_phonon.model import load_calculator
from m3gnet_phonon.relax import relax_structure
from m3gnet_phonon.phonon import build_and_compute
from m3gnet_phonon.properties import compute_all
from m3gnet_phonon.output import write_report

s = read_structure("Si.cif")
calc = load_calculator()  # M3GNet-MP-2025
relaxed = relax_structure(s, calc, fmax=0.005)
data = build_and_compute(relaxed.structure, calc, mesh=(20, 20, 20))
report = compute_all(
    relaxed.structure, data,
    relax_energy_eV=relaxed.energy,
    relax_volume_A3=relaxed.structure.lattice.volume,
)
print(f"Max frequency: {report.max_freq_K:.1f} K")
print(f"Stable: {report.dynamically_stable}")
write_report(report, "output/Si")
```

### Installation

```bash
# Basic
pip install -e .

# With dev tools (pytest, coverage)
pip install -e ".[dev]"
```

**Requirements**: Python 3.10+, ASE, pymatgen, phonopy, matgl, matplotlib, pyyaml, tqdm, **seekpath**

**First run**: MatGL downloads the M3GNet weights (~50 MB) from Hugging Face to `~/.cache/matgl/`. If `huggingface.co` is blocked, set `HF_ENDPOINT=https://hf-mirror.com`.

### CLI Usage

```
m3gnet-phonon compute [options]

Required:
  -i, --input PATH         Structure file or directory

Output:
  -o, --output DIR        Output directory (default: ./m3gnet_phonon_out/)
  -c, --config FILE       YAML config file
  --no-plots               Skip PNG generation
  --no-relax               Skip geometry relaxation

Calculation:
  -j, --nprocs N          Parallel workers (default: 1)
  --supercell JSON        3x3 matrix, e.g. '[[2,0,0],[0,2,0],[0,0,2]]'
  --displacement ANG      Finite displacement (default: 0.01)
  --mesh N,N,N             q-mesh (default: 20,20,20)
  --temperature K         Thermal properties T (default: 300)
  --model-name NAME        MatGL model (default: M3GNet-PES-MatPES-PBE-2025.2)
```

### Output Structure

```
output/
├── Si/
│   ├── report.json        # 9 indicators + full data
│   ├── phonon_dos.png     # Phonon DOS
│   ├── phonon_band.png    # Phonon band structure (seekpath)
│   └── thermal.png        # Heat capacity
├── NaCl/
│   └── ... (same files)
└── summary.json           # Batch summary
```

### Performance

| System | Atoms | Time (CPU) | Parallel (4) |
|--------|-------|------------|--------------|
| Si (2-atom prim) | 16 | 25 s | 7 s |
| NaCl (8-atom prim) | 64 | 90 s | 25 s |
| 164 structures | various | 30 min | 10 min |

GPU acceleration (CUDA) typically 5-10× faster.

### Documentation

- [MANUAL.md](MANUAL.md) — Full technical manual (1614 lines, English with diagrams)
- [Paper summary](../01_paper_summary.md) — Loew et al. 2025 paper analysis (Chinese)

### Citation

If you use this software, please cite:

```bibtex
@article{Loew2025UMIPs,
  title   = {Universal machine learning interatomic potentials are ready for phonons},
  author  = {Loew, Antoine and Sun, Dewen and Wang, Hai-Chen and Botti, Silvana and Marques, Miguel A. L.},
  journal = {npj Computational Materials},
  volume  = {11},
  pages   = {178},
  year    = {2025},
  doi     = {10.1038/s41524-025-01650-1}
}

@article{Chen2022M3GNet,
  title   = {A universal graph deep learning interatomic potential for the periodic table},
  author  = {Chen, Chi and Ong, Shyue Ping},
  journal = {Nature Computational Science},
  volume  = {2},
  pages   = {718--728},
  year    = {2022},
  doi     = {10.1038/s43588-022-00349-3}
}

@article{Togo2023Phonopy,
  title   = {First-principles phonon calculations with Phonopy and Phono3py},
  author  = {Togo, Atsushi},
  journal = {Journal of the Physical Society of Japan},
  volume  = {92},
  pages   = {012001},
  year    = {2023},
  doi     = {10.7566/JPSJ.92.012001}
}
```

### License

MIT

---

<a name="中文"></a>

## 中文

使用 [MatGL](https://github.com/materialsvirtuallab/matgl) 实现的 [M3GNet](https://doi.org/10.1038/s43588-022-00349-3) 通用机器学习原子间势计算晶体声子性质。

配套论文：**Loew et al., "Universal machine learning interatomic potentials are ready for phonons"**，*npj Comput. Mater.* **11**:178 (2025)，[DOI: 10.1038/s41524-025-01650-1](https://doi.org/10.1038/s41524-025-01650-1)。

### 特性

- **9 项声子指标**：最大频率、振动熵、Helmholtz 自由能、热容、态密度、平均声速、动力学稳定性、声子能带、力常数
- **seekpath (HPKOT) 自动 q-path**：高对称点标签（Γ/X/M/K/A/L/H），200 点/段光滑曲线
- **多策略级联松弛**：FIRE+sym → BFGS+sym → FIRE+nosym → FIRE+ions（4 策略）
- **批处理并行**：`multiprocessing.Pool` 多进程（164 结构 ~10 分钟）
- **JSON + PNG 报告**：每个结构 3 张 publication-quality 图
- **可重现**：默认与论文方法论严格一致

### 快速开始

```bash
git clone https://github.com/<your-username>/M3GNet_Phonon.git
cd M3GNet_Phonon
pip install -e .

# 单结构
m3gnet-phonon compute -i examples/Si.cif -o ./out

# 批量 4 并行
m3gnet-phonon compute -i ./structures/ -o ./out -j 4
```

### Python API

```python
from m3gnet_phonon.io import read_structure
from m3gnet_phonon.model import load_calculator
from m3gnet_phonon.relax import relax_structure
from m3gnet_phonon.phonon import build_and_compute
from m3gnet_phonon.properties import compute_all
from m3gnet_phonon.output import write_report

s = read_structure("Si.cif")
calc = load_calculator()  # M3GNet-MP-2025
relaxed = relax_structure(s, calc, fmax=0.005)
data = build_and_compute(relaxed.structure, calc, mesh=(20, 20, 20))
report = compute_all(
    relaxed.structure, data,
    relax_energy_eV=relaxed.energy,
    relax_volume_A3=relaxed.structure.lattice.volume,
)
print(f"最大频率: {report.max_freq_K:.1f} K")
print(f"动力学稳定: {report.dynamically_stable}")
write_report(report, "output/Si")
```

### 安装

```bash
# 基础
pip install -e .

# 含开发工具（pytest、coverage）
pip install -e ".[dev]"
```

**要求**：Python 3.10+，ASE、pymatgen、phonopy、matgl、matplotlib、pyyaml、tqdm、**seekpath**

**首次运行**：MatGL 从 Hugging Face 下载 M3GNet 权重（~50 MB）至 `~/.cache/matgl/`。若 `huggingface.co` 被屏蔽，设置 `HF_ENDPOINT=https://hf-mirror.com`。

### CLI 用法

```
m3gnet-phonon compute [options]

必选:
  -i, --input PATH         结构文件或目录

输出:
  -o, --output DIR        输出目录
  -c, --config FILE       YAML 配置文件
  --no-plots               跳过 PNG 生成
  --no-relax               跳过几何松弛

计算:
  -j, --nprocs N          并行进程数（默认 1）
  --supercell JSON        3x3 矩阵
  --displacement ANG      有限位移距离（默认 0.01）
  --mesh N,N,N             q 网格（默认 20,20,20）
  --temperature K         温度（默认 300）
  --model-name NAME        MatGL 模型名（默认 M3GNet-PES-MatPES-PBE-2025.2）
```

### 输出结构

```
output/
├── Si/
│   ├── report.json        # 9 项指标 + 完整数据
│   ├── phonon_dos.png     # 声子态密度
│   ├── phonon_band.png    # 声子能带（seekpath）
│   └── thermal.png        # 热容
├── NaCl/
│   └── ... (同上)
└── summary.json           # 批量汇总
```

### 性能

| 系统 | 原子数 | 时间 (CPU) | 4 并行 |
|------|--------|-----------|---------|
| Si (2 原子原胞) | 16 | 25 s | 7 s |
| NaCl (8 原子原胞) | 64 | 90 s | 25 s |
| 164 结构 | 不一 | 30 min | 10 min |

GPU 加速（CUDA）通常快 5-10 倍。

### 文档

- [MANUAL.md](MANUAL.md) — 完整技术手册（1614 行，含架构图与示例）
- [论文总结](../01_paper_summary.md) — Loew et al. 2025 论文分析（中文）

### 引用

如使用本软件，请引用：

```bibtex
@article{Loew2025UMIPs,
  title   = {通用机器学习原子间势已可用于声子计算},
  author  = {Loew, Antoine and Sun, Dewen and Wang, Hai-Chen and Botti, Silvana and Marques, Miguel A. L.},
  journal = {npj Computational Materials},
  volume  = {11},
  pages   = {178},
  year    = {2025},
  doi     = {10.1038/s41524-025-01650-1}
}

@article{Chen2022M3GNet,
  title   = {面向周期表的通用图深度学习原子间势},
  author  = {Chen, Chi and Ong, Shyue Ping},
  journal = {Nature Computational Science},
  volume  = {2},
  pages   = {718--728},
  year    = {2022},
  doi     = {10.1038/s43588-022-00349-3}
}

@article{Togo2023Phonopy,
  title   = {使用 Phonopy 和 Phono3py 进行第一性原理声子计算},
  author  = {Togo, Atsushi},
  journal = {Journal of the Physical Society of Japan},
  volume  = {92},
  pages   = {012001},
  year    = {2023},
  doi     = {10.7566/JPSJ.92.012001}
}
```

### 许可

MIT
