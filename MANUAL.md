# M3GNet_Phonon 技术手册

**版本**：0.1.0
**适用读者**：研究者、开发者、系统集成工程师
**最后更新**：2026-07-10

## 版本变更摘要（v0.1.0 → 当前）

- ✅ **多策略几何松弛**（FIRE+BFGS+nosym+ions-only 4 策略级联）
- ✅ **seekpath 自动 q-path**（HPKOT 标准高对称路径，200 点/段光滑曲线）
- ✅ **改进的声子能带图**（带高对称点标签、累积距离、空间群标注）
- ✅ **修复 band 数据序列化 bug**（inhomogeneous 段长度处理）
- ✅ **predict_batch.py 批量预测脚本**（multiprocessing + seekpath + PNG 输出）
- ✅ **更新默认模型** 为 `M3GNet-PES-MatPES-PBE-2025.2`（新版）
- ✅ **36/36 快速测试通过**，代码覆盖率 65%

---

## 目录

1. [概述](#1-概述)
2. [架构与设计](#2-架构与设计)
3. [安装与环境配置](#3-安装与环境配置)
4. [命令行接口 (CLI)](#4-命令行接口-cli)
5. [Python API 参考](#5-python-api-参考)
6. [配置文件详解](#6-配置文件详解)
7. [输入与输出格式](#7-输入与输出格式)
8. [9 项声子指标详细说明](#8-9-项声子指标详细说明)
9. [计算流程详解](#9-计算流程详解)
10. [性能优化指南](#10-性能优化指南)
11. [测试与质量保证](#11-测试与质量保证)
12. [故障排查](#12-故障排查)
13. [扩展开发指南](#13-扩展开发指南)
14. [引用与许可](#14-引用与许可)

---

## 1. 概述

### 1.1 项目简介

**M3GNet_Phonon** 是 Loew et al. (2025) "Universal machine learning interatomic potentials are ready for phonons" 论文的配套计算工具，使用 [M3GNet](https://doi.org/10.1038/s43588-022-00349-3)（Chen & Ong 2022）的现代继任者 [MatGL](https://github.com/materialsvirtuallab/matgl) 实现，对无机晶体进行 9 项简谐声子性质计算。

### 1.2 核心特性

| 特性 | 描述 |
|------|------|
| **9 项声子指标** | 最大频率、振动熵、Helmholtz 自由能、热容、态密度、平均声速、动力学稳定性、声子能带、力常数 |
| **批量并行** | `multiprocessing.Pool` 多进程处理 |
| **可重现** | 默认配置与论文方法论严格一致 |
| **可扩展** | 模块化设计，易于添加新模型后端 |
| **双接口** | CLI 与 Python API 并重 |
| **离线友好** | 慢测试自动跳过无网络环境 |

### 1.3 与同类工具的对比

| 工具 | 后端 | 是否需要 DFT | 声子完整度 |
|------|------|-------------|-----------|
| **M3GNet_Phonon** | MatGL M3GNet | 否 | 9 项指标 |
| VASP+Phonopy | DFT | 是 | 完整 |
| Phonopy 单独 | 用户力计算器 | 取决于 | 完整 |
| Phono3py | 三阶力常数 | 是 | 含三声子 |

### 1.4 适用场景

✅ **推荐**：
- 大量材料的高通量声子筛选
- 教学/教学演示
- 与传统 DFT 互补的快速预测

⚠️ **谨慎**：
- 强关联体系（如 Mott 绝缘体）
- 磁性材料
- 高压相（>50 GPa）

❌ **不适用**：
- 非简谐效应（热膨胀、热导率）
- 电-声子耦合
- 表面/界面声子

---

## 2. 架构与设计

### 2.1 模块结构

```
src/phonon_prediction/
├── __init__.py         # 版本常量
├── __main__.py         # python -m phonon_prediction 入口
├── cli.py              # argparse 命令行解析
├── config.py           # Config dataclass + YAML 加载
├── io.py               # 结构文件解析
├── model.py            # MatGL M3GNet 加载
├── relax.py            # 多策略几何松弛
├── phonon.py           # Phonopy 力常数
├── band.py             # ⭐ seekpath 自动 q-path 与光滑能带计算
├── properties.py       # 9 项指标计算
├── output.py           # JSON + PNG 输出（含 seekpath band plot）
└── parallel.py         # 多进程批处理
```

**scripts/** 额外提供：
- `predict_batch.py` — 批量预测脚本（CLI 工具，multiprocessing + seekpath + PNG）

### 2.2 数据流

```
用户输入 (CLI 或 Python API)
   ↓
cli.compute_main() / run_batch() / scripts/predict_batch.py
   ↓
io.discover_inputs()           # 列出所有结构文件
   ↓
[对每个结构，并行 worker]
   ↓
io.read_structure()            # 解析为 pymatgen Structure
   ↓
model.load_calculator()        # 加载 MatGL M3GNet (lru_cache)
   ↓
relax.relax_structure()        # ⭐ 4 策略级联：FIRE → BFGS → FIRE 无对称 → FIRE 仅离子
   ↓
phonon.build_and_compute()     # Phonopy 有限位移法（calculator 存储在 ph._calculator）
   ↓
properties.compute_all()       # 9 项指标 + thermal + DOS
   ↓
  band.compute_band_with_seekpath()  # ⭐ seekpath 生成 HPKOT q-path，光滑曲线
   ↓
output.write_report()          # JSON 报告 + PNG 图表（含 phonon_band.png）
   ↓
[汇总]
output.write_summary()         # summary.json
```

### 2.3 设计原则

1. **KISS**（Keep It Simple）：每个模块单一职责，< 250 行
2. **DRY**（Don't Repeat Yourself）：通过 `lru_cache` 避免重复加载模型
3. **YAGNI**（You Aren't Gonna Need It）：仅实现论文的 9 项指标
4. **不可变数据**：`Config` 与 `PhononReport` 是 `frozen` dataclass
5. **优雅失败**：所有错误返回 `PhononReport(status="...", error_message="...")` 而非抛异常

### 2.4 性能特性

- **模型缓存**：`load_calculator` 使用 `lru_cache(maxsize=4)`，单次会话内多结构共享同一模型
- **力去漂移**：自动修正声学支求和规则
- **声子对称性**：调用 `symmetrize_force_constants()` 利用结构对称性
- **密度网格插值**：粗网格 → 密网格的 Fourier 插值

---

## 3. 安装与环境配置

### 3.1 系统要求

- **Python**：3.10+（推荐 3.11）
- **操作系统**：Linux / macOS / Windows
- **内存**：单结构约 500 MB；多进程线性增长
- **磁盘**：至少 1 GB（含模型缓存 ~50 MB）

### 3.2 安装步骤

#### 3.2.1 基础安装

```bash
git clone <repository>  # 或解压 tarball
cd M3GNet_Phonon
pip install -e .
```

#### 3.2.2 完整安装（含测试与覆盖率）

```bash
pip install -e ".[dev]"
```

#### 3.2.3 验证安装

```bash
phonon-prediction --version
# 输出: phonon-prediction 0.1.0
```

### 3.3 首次运行配置

首次调用 `load_calculator()` 时，MatGL 会从 Hugging Face 下载 M3GNet 权重（~50 MB）至 `~/.cache/matgl/`。

#### 3.3.1 受限网络环境

如果 `huggingface.co` 不可达：

```bash
# 1. 预先在能访问 HuggingFace 的机器下载
huggingface-cli download materialyze/M3GNet-MP-2021.2.8-PES \
  --local-dir ~/.cache/matgl/M3GNet-MP-2021.2.8-PES

# 2. 设置离线模式
export HF_HUB_OFFLINE=1

# 3. 运行
phonon-prediction compute -i Si.cif -o ./out
```

#### 3.3.2 镜像或代理

```bash
export HF_ENDPOINT=https://hf-mirror.com
phonon-prediction compute -i Si.cif -o ./out
```

### 3.4 依赖项

```toml
[project.dependencies]
- matgl>=1.0              # PyTorch M3GNet 继任者
- ase>=3.22               # 原子模拟环境
- pymatgen>=2024.1        # 材料结构库
- phonopy>=2.20           # 声子计算
- numpy>=1.24             # 数值计算
- matplotlib>=3.7         # 绘图
- pyyaml>=6.0             # 配置解析
- tqdm>=4.65              # 进度条
```

---

## 4. 命令行接口 (CLI)

### 4.1 命令结构

```
phonon-prediction [--version] {compute} [options]
```

### 4.2 全局选项

| 选项 | 描述 |
|------|------|
| `--version` | 显示版本并退出 |
| `--help`, `-h` | 显示帮助 |

### 4.3 `compute` 子命令

```
phonon-prediction compute [options]
```

#### 4.3.1 必选参数

| 参数 | 说明 |
|------|------|
| `--input`, `-i PATH` | 结构文件或目录路径（必填） |

#### 4.3.2 输出控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--output`, `-o DIR` | `./phonon_prediction_out/` | 输出根目录 |
| `--config`, `-c FILE` | (内置默认) | YAML 配置文件 |
| `--no-plots` | False | 跳过 PNG 生成，仅输出 JSON |
| `--no-relax` | False | 跳过几何松弛（直接声子计算） |

#### 4.3.3 计算参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--nprocs`, `-j N` | 1 | 并行 worker 数 |
| `--supercell JSON` | `[[2,0,0],[0,2,0],[0,0,2]]` | 超胞矩阵 |
| `--displacement A` | 0.01 | 有限位移距离 (Å) |
| `--mesh N,N,N` | `20,20,20` | q 网格 |
| `--temperature K` | 300 | 热力学量评估温度 |
| `--model-name NAME` | `M3GNet-PES-MatPES-PBE-2025.2` | MatGL 模型名 |

### 4.4 使用示例

#### 4.4.1 单结构

```bash
phonon-prediction compute -i examples/Si.cif -o ./out
```

#### 4.4.2 批量 + 并行

```bash
phonon-prediction compute \
  -i ./materials/ \
  -o ./batch_results/ \
  -j 8 \
  --mesh 20,20,20 \
  --temperature 300
```

#### 4.4.3 自定义超胞

```bash
phonon-prediction compute -i Si.cif -o ./out \
  --supercell '[[3,0,0],[0,3,0],[0,0,3]]' \
  --displacement 0.015
```

#### 4.4.4 快速测试模式（1x1x1 超胞 + 粗网格）

```bash
phonon-prediction compute -i Si.cif -o ./quick \
  --supercell '[[1,0,0],[0,1,0],[0,0,1]]' \
  --mesh 5,5,5 \
  --no-plots
```

#### 4.4.5 仅 JSON 输出（用于流水线）

```bash
phonon-prediction compute -i Si.cif -o ./out --no-plots
ls out/Si/
# report.json
```

### 4.5 输出结构

```
output/
├── Si/
│   ├── report.json        # 9 项指标 + 计算元数据
│   ├── phonon_dos.png     # 声子态密度
│   ├── phonon_band.png    # 声子能带
│   └── thermal.png        # 热容
├── NaCl/
│   └── ... (同上)
└── summary.json           # 批量汇总
```

### 4.6 退出码

| 退出码 | 含义 |
|--------|------|
| 0 | 全部成功 |
| 1 | 部分失败（详见 summary.json） |
| 2 | 参数错误（argparse） |

---

## 5. Python API 参考

### 5.1 顶层导入

```python
import phonon_prediction
from phonon_prediction import (
    config, io, model, relax, phonon, properties, output, parallel, cli
)
```

### 5.2 `phonon_prediction.config`

#### `Config` dataclass

```python
@dataclass(frozen=True)
class Config:
    model_name: str = "M3GNet-PES-MatPES-PBE-2025.2"  # 默认模型
    device: str = "auto"
    supercell_matrix: list[list[int]] = [[2,0,0],[0,2,0],[0,0,2]]
    displacement: float = 0.01
    mesh: tuple[int, int, int] = (20, 20, 20)
    temperature: float = 300.0
    fmax: float = 0.005
    steps: int = 500
    fix_symmetry: bool = True
    relax_cell: bool = True
    imaginary_threshold_K: float = -50.0
    nprocs: int = 1
    output_formats: tuple[str, ...] = ("json", "png")
```

**类方法**：

```python
@classmethod
def from_yaml(cls, path: Path | None) -> "Config":
    """从 YAML 加载配置，path=None 使用默认值。"""
```

**实例方法**：

```python
def merge_cli(self, **overrides) -> "Config":
    """返回新 Config，仅已知字段可覆盖。"""
```

**示例**：

```python
from pathlib import Path
from phonon_prediction.config import Config

# 默认
cfg = Config()

# 从 YAML
cfg = Config.from_yaml(Path("my_config.yaml"))

# 合并 CLI 参数
cfg = cfg.merge_cli(nprocs=4, displacement=0.015)

# 错误：未知字段
cfg.merge_cli(foo=1)  # → TypeError: Unknown config field: 'foo'
```

### 5.3 `phonon_prediction.io`

#### `read_structure(path)`

```python
def read_structure(path: str | Path) -> Structure:
    """从文件读取 pymatgen Structure。"""
```

支持格式：`.cif`、`.vasp`/`.poscar`/POSCAR/CONTCAR、`.json`、`.xsf`、`.extxyz`/`.xyz`

**异常**：
- `FileNotFoundError`：文件不存在
- `UnsupportedFormatError`：格式不支持

**示例**：

```python
from phonon_prediction.io import read_structure
s = read_structure("Si.cif")
print(s.composition.reduced_formula)  # "Si"
print(s.lattice.a)  # 5.4309
```

#### `discover_inputs(path)`

```python
def discover_inputs(path: str | Path) -> list[Path]:
    """如果是文件返回 [path]；如果是目录返回所有结构文件。"""
```

**示例**：

```python
from phonon_prediction.io import discover_inputs
paths = discover_inputs("./materials/")
# [PosixPath('materials/Si.cif'), PosixPath('materials/NaCl.cif'), ...]
```

### 5.4 `phonon_prediction.model`

#### `load_calculator(model_name, device)`

```python
@lru_cache(maxsize=4)
def load_calculator(
    model_name: str = "M3GNet-MP-2021.2.8-PES",
    device: str = "auto",
) -> ASE Calculator:
    """加载 MatGL M3GNet 预训练模型作为 ASE Calculator。
    
    缓存：相同参数返回相同实例。
    """
```

**参数**：
- `model_name`：MatGL 模型名（默认 `M3GNet-MP-2021.2.8-PES`）
- `device`：`"auto"` / `"cpu"` / `"cuda"`

**示例**：

```python
from phonon_prediction.model import load_calculator

# CPU 强制
calc = load_calculator(device="cpu")

# 自动选择（CUDA 可用时用 GPU）
calc = load_calculator(device="auto")
```

### 5.5 `phonon_prediction.relax`

#### `RelaxResult` dataclass

```python
@dataclass(frozen=True)
class RelaxResult:
    structure: Structure       # 松弛后的 pymatgen Structure
    energy: float             # eV
    stress: np.ndarray        # GPa, shape (3, 3)
    converged: bool
    n_steps: int
    strategy: str             # ⭐ 哪条策略成功（FIRE+sym / BFGS+sym / FIRE+nosym / FIRE+ions）
```

#### `relax_structure(structure, calculator, ...)`

```python
def relax_structure(
    structure: Structure,
    calculator,
    fmax: float = 0.005,
    steps: int = 500,
    fix_symmetry: bool = True,
    relax_cell: bool = True,
) -> RelaxResult:
    """使用 M3GNet 力与应力做几何松弛。

    ⭐ 4 策略级联：
      1. FIRE + 对称性约束 + cell 弛豫
      2. BFGS + 对称性约束 + cell 弛豫
      3. FIRE + 无对称性约束 + cell 弛豫
      4. FIRE + 对称性约束 + 仅离子弛豫（不弛豫 cell）

    首个成功策略返回；若全部失败，保留最低能量结果。
    优化器：ASE FIRE 或 BFGS
    滤波器：FrechetCellFilter（允许 cell 形变）
    力监控：>10000 eV/Å² 触发 UnphysicalForcesError
    """
```

**示例**：

```python
from phonon_prediction.relax import relax_structure
from phonon_prediction.model import load_calculator
from pymatgen.core import Structure

s = Structure.from_file("Si.cif")
calc = load_calculator()
result = relax_structure(s, calc, fmax=0.005, steps=200)

if result.converged:
    print(f"Energy: {result.energy:.4f} eV")
    print(f"Volume: {result.structure.lattice.volume:.2f} A^3")
else:
    print("Did not converge")
```

### 5.6 `phonon_prediction.phonon`

#### `PhononData` dataclass

```python
@dataclass(frozen=True)
class PhononData:
    phonopy: phonopy.Phonopy
    commensurate_frequencies: np.ndarray  # (n_q, 3*N_atoms) THz
    commensurate_qpoints: np.ndarray     # (n_q, 3)
    mesh: tuple[int, int, int]
```

#### `build_and_compute(structure, calculator, ...)`

```python
def build_and_compute(
    structure: Structure,
    calculator,
    supercell_matrix: Sequence[Sequence[int]] = ((2,0,0),(0,2,0),(0,0,2)),
    displacement: float = 0.01,
    mesh: tuple[int, int, int] = (20, 20, 20),
) -> PhononData:
    """构建 Phonopy、生成位移、采集力、计算力常数。

    重要：phonopy 对象上会存储 calculator (`ph._calculator`)，供后续
    seekpath 重建能带计算时复用 force constants。
    """
```

**示例**：

```python
from phonon_prediction.phonon import build_and_compute

data = build_and_compute(
    relaxed_structure, calc,
    supercell_matrix=[[2,0,0],[0,2,0],[0,0,2]],
    displacement=0.01,
    mesh=(20, 20, 20),
)
print(f"commensurate freqs shape: {data.commensurate_frequencies.shape}")
# (1, 6) for 2-atom primitive
```

### 5.6.5 `phonon_prediction.band` ⭐ 新增

#### `BandStructureData` dataclass

```python
@dataclass(frozen=True)
class BandStructureData:
    distances: np.ndarray            # (n_total,) 累积距离 (1/Å)
    frequencies: np.ndarray          # (n_total, n_modes) THz
    labels: list[str]                # 高对称点标签 ["GAMMA", "M", "K", ...]
    tick_positions: list[float]      # 标签的累积距离位置
    primitive_structure: Structure   # seekpath 标准化原胞
    n_segments: int                   # 段数
    segment_sizes: list[int]         # 每段 k-点数
```

#### `compute_band_with_seekpath(structure, phonopy_obj, ...)`

```python
def compute_band_with_seekpath(
    structure: Structure,
    phonopy_obj,
    supercell_matrix: Sequence[Sequence[int]] = None,
    displacement: float = 0.01,
    n_points_per_segment: int = 200,
) -> BandStructureData:
    """使用 seekpath (HPKOT 配方) 自动生成 q-path 并计算能带。

    步骤：
      1. seekpath 探测空间群 → 标准化原胞
      2. 自动生成 HPKOT 标准高对称路径（如 Γ-X-M-Γ-R 或 Γ-M-K-Γ-A-L-H）
      3. 沿路径插值生成 200 点/段的密集 k 网格（光滑曲线）
      4. 评估声子频率，输出累积距离 + 标签

    智能优化：若输入已是 seekpath 原胞，复用现有 force constants。
    """
```

**使用示例**：

```python
from phonon_prediction.io import read_structure
from phonon_prediction.phonon import build_and_compute
from phonon_prediction.model import load_calculator
from phonon_prediction.band import compute_band_with_seekpath
from pathlib import Path

calc = load_calculator()
s = read_structure(Path("Si.cif"))
data = build_and_compute(s, calc, supercell_matrix=[[2,0,0],[0,2,0],[0,0,2]], mesh=(20,20,20))
band = compute_band_with_seekpath(s, data.phonopy, n_points_per_segment=200)
print(f"Labels: {band.labels}")  # ['GAMMA', 'X', 'M', 'GAMMA', 'R', 'X', 'M']
print(f"Distances: [{band.distances[0]:.3f}, ..., {band.distances[-1]:.3f}] 1/Å")
print(f"Total k-points: {len(band.distances)}")
print(f"Space group: {band.primitive_structure.get_space_group_info()[1]}")
```

**常见 q-path 示例**（HPKOT 配方）：

| 晶系 | q-path |
|------|--------|
| FCC | Γ-X-M-Γ-R-X-M |
| BCC | Γ-H-N-Γ-P-H |
| 六方 | Γ-M-K-Γ-A-L-H |
| 简单立方 | Γ-X-M-Γ-R-X-M |
| 正交 | Γ-Y-C₀-Γ-Z-A₀-T-Y-S-R-Z-T |

### 5.7 `phonon_prediction.properties`

#### `PhononReport` dataclass

```python
@dataclass
class PhononReport:
    material_id: str
    formula: str
    supercell_matrix: list[list[int]]
    mesh: list[int]
    displacement: float
    n_atoms: int
    relax_energy_eV: float
    relax_volume_A3: float
    max_freq_K: float
    entropy_300K_J_per_K_mol: float
    free_energy_300K_kJ_per_mol: float
    heat_capacity_300K_J_per_K_mol: float
    avg_sound_velocity_m_per_s: float
    dynamically_stable: bool
    phonon_dos: dict
    phonon_band: dict
    force_constants_summary: dict
    calculation_time_s: float
    status: str  # "success" | "relax_failed" | "computation_error"
    error_message: str | None
```

**方法**：

```python
def to_dict(self) -> dict:
    """转字典用于 JSON 序列化。"""
```

#### `compute_all(structure, phonon_data, ...)`

```python
def compute_all(
    structure: Structure,
    phonon_data: PhononData,
    relax_energy_eV: float,
    relax_volume_A3: float,
    temperature: float = 300.0,
    imaginary_threshold_K: float = -50.0,
) -> PhononReport:
    """计算所有 9 项声子指标。

    内部流程：
    1. run_mesh() → DOS 数据
    2. run_thermal_properties() → 熵/自由能/热容
    3. ⭐ band.compute_band_with_seekpath() → seekpath 自动 q-path + 光滑能带
    4. compute_max_freq_K、compute_dynamical_stability、compute_sound_velocity
    """
```

**辅助函数**（可在隔离测试中使用）：

```python
def thz_to_kelvin(freq_THz) -> float | np.ndarray:
    """1 THz = 47.9924 K"""

def evcell_to_kjmol(energy_eV: float, n_formula_units: int) -> float:
    """Convert eV/cell → kJ/mol per formula unit."""

def compute_max_freq_K(commensurate_freqs_THz) -> float:
    """Max |freq| across all q-points and modes, in K."""

def compute_dynamical_stability(commensurate_freqs_K, threshold_K=-50.0) -> bool:
    """True iff all freqs >= threshold_K."""

def compute_sound_velocity_from_phonopy(phonopy_obj) -> float:
    """Average sound velocity (m/s) along x, y, z."""
```

### 5.8 `phonon_prediction.output`

#### `write_report(report, output_dir, output_formats)`

```python
def write_report(
    report: PhononReport,
    output_dir: Path,
    output_formats: Sequence[str] = ("json", "png"),
) -> None:
    """写单个报告。JSON 始终包含完整 9 项指标。

    PNG 文件（若启用）：
      - phonon_dos.png     声子态密度
      - phonon_band.png    ⭐ seekpath 自动 q-path + 200 点/段光滑曲线
      - thermal.png        热容
    """
```

#### `write_report(report, output_dir, output_formats)`

```python
def write_report(
    report: PhononReport,
    output_dir: Path,
    output_formats: Sequence[str] = ("json", "png"),
) -> None:
    """写单个报告。JSON 始终包含完整 9 项指标。"""
```

#### `write_summary(reports, output_path)`

```python
def write_summary(reports: Sequence[PhononReport], output_path: Path) -> None:
    """写批量汇总 JSON。包含 n_structures / n_success / n_unstable / reports 列表。"""
```

**示例**：

```python
from pathlib import Path
from phonon_prediction.output import write_report, write_summary

write_report(report, Path("output/Si"), output_formats=["json", "png"])
write_summary([report1, report2], Path("output/summary.json"))
```

### 5.9 `phonon_prediction.parallel`

#### `run_batch(structures, config, output_dir, nprocs)`

```python
def run_batch(
    structures: Sequence[tuple[str, Path]],
    config: Config,
    output_dir: Path,
    nprocs: int = 1,
) -> list[PhononReport]:
    """批量处理多结构，可并行。
    
    structures: [(material_id, file_path), ...]
    返回: 与输入等长的 PhononReport 列表
    """
```

**完整 Python API 端到端示例**：

```python
from pathlib import Path
from phonon_prediction.io import read_structure, discover_inputs
from phonon_prediction.model import load_calculator
from phonon_prediction.relax import relax_structure
from phonon_prediction.phonon import build_and_compute
from phonon_prediction.properties import compute_all
from phonon_prediction.output import write_report, write_summary
from phonon_prediction.config import Config

# 1. 加载结构
paths = discover_inputs("./materials/")
structures = [(p.stem, p) for p in paths]

# 2. 准备输出
output_dir = Path("./results")
output_dir.mkdir(exist_ok=True)

# 3. 加载 M3GNet（仅一次，复用于所有结构）
calc = load_calculator()

# 4. 处理每个结构
reports = []
for mid, path in structures:
    s = read_structure(path)
    
    # 松弛
    relax_result = relax_structure(s, calc, fmax=0.005, steps=200)
    if not relax_result.converged:
        print(f"{mid}: relaxation failed")
        continue
    
    # 声子
    phonopy_data = build_and_compute(
        relax_result.structure, calc,
        supercell_matrix=[[2,0,0],[0,2,0],[0,0,2]],
        displacement=0.01, mesh=(20, 20, 20),
    )
    
    # 9 项指标
    report = compute_all(
        relax_result.structure, phonopy_data,
        relax_energy_eV=relax_result.energy,
        relax_volume_A3=relax_result.structure.lattice.volume,
    )
    report.material_id = mid
    
    # 输出
    write_report(report, output_dir / mid)
    reports.append(report)

# 5. 汇总
write_summary(reports, output_dir / "summary.json")
print(f"Done. {len(reports)} structures processed.")
```

---

## 6. 配置文件详解

### 6.1 完整配置示例

```yaml
# configs/my_config.yaml
model:
  name: M3GNet-PES-MatPES-PBE-2025.2
  device: auto

phonon:
  supercell_matrix: [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
  displacement: 0.01   # Angstrom
  mesh: [20, 20, 20]
  temperature: 300     # K
  symprec: 1.0e-5

relax:
  fmax: 0.005          # eV/Angstrom
  steps: 500
  fix_symmetry: true
  relax_cell: true

stability:
  imaginary_threshold: -50   # K (低于此为虚频)

output:
  formats: [json, png]   # 或 ["json"] 仅 JSON

parallel:
  nprocs: 1              # 1 = 串行
```

### 6.2 配置优先级

1. **CLI 参数**（最高优先级）
2. **用户 YAML**（`--config` 指定）
3. **内置默认**（最低优先级）

```python
# 等价于: Config() → Config.from_yaml(user_yaml) → Config.merge_cli(args)
```

### 6.3 高级场景配置

#### 6.3.1 高通量（粗网格加速）

```yaml
phonon:
  mesh: [10, 10, 10]   # 粗 5 倍于 20×20×20
  supercell_matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # 1x1x1
```

#### 6.3.2 高精度（小步长 + 大超胞）

```yaml
phonon:
  displacement: 0.005   # 半默认
  supercell_matrix: [[3, 0, 0], [0, 3, 0], [0, 0, 3]]  # 3x3x3
  mesh: [40, 40, 40]
```

#### 6.3.3 大批量并行

```yaml
parallel:
  nprocs: 16
output:
  formats: [json]   # 跳过 PNG 加速
```

---

## 7. 输入与输出格式

### 7.1 输入格式

| 格式 | 扩展名 | 自动检测 |
|------|--------|----------|
| CIF | `.cif` | ✅ |
| VASP POSCAR | `POSCAR`, `CONTCAR`, `.vasp`, `.poscar` | ✅ |
| pymatgen JSON | `.json` | ✅ |
| XCrysDen | `.xsf` | ✅ |
| ASE extxyz | `.extxyz`, `.xyz` | ✅ |

**CIF 注意事项**：
- 必须包含 `_atom_site_*` 字段
- 对称性可选（pymatgen 会自动推断）
- 占用率默认为 1.0

### 7.2 输出 JSON 结构

#### 7.2.1 `report.json`（单结构）

```json
{
  "material_id": "Si",
  "formula": "Si8",
  "calculation_time_s": 45.2,
  "status": "success",
  "error_message": null,
  "input": {
    "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
    "mesh": [20, 20, 20],
    "displacement": 0.01,
    "temperature": 300
  },
  "relaxation": {
    "energy_eV": -12.45,
    "volume_A3": 160.18,
    "n_atoms": 8
  },
  "phonon_properties": {
    "max_freq_K": 580.3,
    "entropy_300K_J_per_K_mol": 65.4,
    "free_energy_300K_kJ_per_mol": -45.2,
    "heat_capacity_300K_J_per_K_mol": 47.8,
    "avg_sound_velocity_m_per_s": 4521.0,
    "dynamically_stable": true
  },
  "phonon_dos": {
    "frequencies_THz": [[...], [...], ...]
  },
  "phonon_band": {
    "distances": [0.0, 0.05, ..., 9.5],         ⭐ seekpath 1D 累积距离
    "frequencies": [[...], [...], ...],         ⭐ (n_pts, n_modes) 平滑数组
    "labels": ["GAMMA", "X", "M", ...],         ⭐ seekpath 标准标签
    "tick_positions": [0.0, 1.05, ...],       ⭐ 标签对应距离
    "n_segments": 9,                            ⭐ HPKOT 段数
    "segment_sizes": [200, 200, ...],          ⭐ 每段 k-点数
    "primitive_formula": "AlB2",               ⭐ seekpath 标准化原胞
    "spacegroup": "P6/mmm"                      ⭐ 探测到的空间群
  },
  "force_constants_summary": {
    "shape": [16, 16, 3, 3],
    "norm": 8.45
  }
}
```

#### 7.2.2 `summary.json`（批量）

```json
{
  "n_structures": 10,
  "n_success": 9,
  "n_relax_failed": 1,
  "n_unstable": 2,
  "reports": [ /* 9 个 PhononReport.to_dict() */ ]
}
```

### 7.3 PNG 图

| 文件 | 内容 | 用途 |
|------|------|------|
| `phonon_dos.png` | 频率 vs 态密度（200 bins 柱状图） | 检测虚频、整体振动特征 |
| `phonon_band.png` | ⭐ **seekpath 200 点/段光滑曲线 + 高对称点标签 + 空间群标注** | 声学支/光学支分离 |
| `thermal.png` | Cv vs T（含 300 K 标记 + Dulong-Petit 参考线） | 经典/量子极限对比 |

### 7.4 解析 JSON 报告

```python
import json
from pathlib import Path

report = json.loads(Path("output/Si/report.json").read_text())
print(f"Max freq: {report['phonon_properties']['max_freq_K']:.1f} K")
print(f"Stable: {report['phonon_properties']['dynamically_stable']}")
```

---

## 8. 9 项声子指标详细说明

### 8.1 指标总览

| # | 指标 | 单位 | 物理意义 | 论文参考 |
|---|------|------|----------|----------|
| 1 | **最大声子频率** | K (47.99 K/THz) | 声子谱上界，约束力常数 | Table 2 |
| 2 | **振动熵** | J/(K·mol) | 振动自由度的无序度 | Table 2 |
| 3 | **Helmholtz 自由能** | kJ/mol | 总自由能 = 静态 + 振动 | Table 2 |
| 4 | **热容 Cv** | J/(K·mol) | 储热能力 | Table 2 |
| 5 | **声子态密度** | 相对强度 | 振动模式密度 | Fig. 4e |
| 6 | **平均声速** | m/s | 声学支速度（杨氏模量代理） | Table 2 |
| 7 | **动力学稳定性** | bool | 是否含虚频 | Table 3 |
| 8 | **声子能带** | THz vs q | 沿高对称路径色散 | Fig. 5 |
| 9 | **力常数** | eV/Å² | 矩阵 (3N×3N) | n/a |

### 8.2 详细公式

#### 8.2.1 最大声子频率

$$\omega_{\max} = \max_{q, \nu} |\omega(q, \nu)|$$

转换：1 THz = 47.9924 K = 33.3564 cm⁻¹

#### 8.2.2 振动熵（300 K）

$$S = -k_B \sum_{q,\nu} \left[ (n_{q\nu}+1)\ln(n_{q\nu}+1) - n_{q\nu}\ln n_{q\nu} \right]$$

其中 $n_{q\nu} = (e^{\hbar\omega/k_BT} - 1)^{-1}$ 是 Bose 占据。

#### 8.2.3 Helmholtz 自由能（300 K）

$$F = E_{\text{static}} + F_{\text{vib}}$$

$$F_{\text{vib}} = \sum_{q,\nu} \left[ \frac{1}{2}\hbar\omega + k_BT \ln(1 - e^{-\hbar\omega/k_BT}) \right]$$

#### 8.2.4 声子态密度（去除 < 0.1 states/THz）

$$g(\omega) = \frac{1}{N_q} \sum_{q,\nu} \delta(\omega - \omega(q, \nu))$$

#### 8.2.5 平均声速

$$\bar{v}_s = \frac{1}{3} \sum_{\alpha=x,y,z} \frac{1}{3} \sum_{i=1}^{3} \left| \frac{\partial \omega_{q,i}}{\partial q_\alpha} \right|_{q\to 0}$$

#### 8.2.6 动力学稳定性

声子在 Γ 点可能因数值噪声出现 -1 K ~ 0 K 的小虚频。本程序允许阈值内（默认 -50 K），超出则标记 `unstable`。

### 8.3 物理一致性检查

| 条件 | 期望 |
|------|------|
| 稳定晶体的 `max_freq_K` | 200 - 2000 K |
| 300 K 时 Cv | 接近 Dulong-Petit 极限 ≈ 3R = 24.94 J/(K·mol) per atom |
| S(300K) | 0 - 200 J/(K·mol) 范围 |
| 声速 | 1000 - 10000 m/s |

---

## 9. 计算流程详解

### 9.1 完整流水线时序

```
时间轴 →
T=0:    加载 M3GNet (~5s, 仅一次)
T=5:    读入结构 (0.1s)
T=5:    ⭐ 4 策略级联松弛 (10-60s, 取决于结构)
T=65:   Phonopy 构建 + 位移生成 (0.5s)
T=66:   力计算 (10-30s, 取决于超胞大小)
T=96:   Force constants + symmetrize (0.5s)
T=97:   run_mesh() (1s)
T=98:   run_thermal_properties() (0.5s)
T=99:   ⭐ seekpath 自动 q-path + 200 点/段能带计算 (0.5-2s)
T=100:  9 项指标 + JSON/PNG 写入 (1s)
─────────────────────────────────
总计: 约 100s / 单结构 (16 原子超胞)
```

### 9.2 错误处理层级

| 错误类型 | 捕获位置 | 行为 |
|----------|----------|------|
| 输入文件不存在 | `io.read_structure` | CLI 立即报错 |
| 模型下载失败 | `model.load_calculator` | CLI 报错退出 |
| 几何松弛力 > 10000 eV/Å² | `relax.relax_structure` | 返回 `converged=False` |
| 几何松弛达到步数限制 | `relax.relax_structure` | 返回 `converged=False` |
| Phonopy 错误 | `phonon.build_and_compute` | 抛异常被 `parallel._process_one` 捕获 |
| 内存溢出 | `parallel.run_batch` | worker 进程崩溃，主进程继续 |
| NaN/Inf | `properties.compute_all` | 不显式处理；可能传播到 `PhononReport` |

### 9.3 Phonopy API 调用顺序（重要）

```python
ph = phonopy.Phonopy(unit, supercell_matrix)
ph.generate_displacements(...)        # 1. 生成超胞
# ... 收集 forces ...
ph.produce_force_constants()           # 2. 计算力常数
ph.symmetrize_force_constants()        # 3. 对称化

# ↓ 之后才能：
ph.run_mesh([20,20,20])                # 4. q 网格（必须先于 thermal）
ph.run_thermal_properties(...)         # 5. 热力学（依赖 mesh）
# 6. ⭐ 声子能带已通过 band.compute_band_with_seekpath() 单独计算
#    (seekpath 使用 force constants 在标准化原胞上重新评估)
```

⚠️ **顺序错误**：`run_thermal_properties()` 在 `run_mesh()` 之前调用会抛 `RuntimeError`。

---

## 10. 性能优化指南

### 10.1 性能基线

| 结构 | 超胞 | 原子数 | 总时长 (CPU) |
|------|------|--------|--------------|
| Si (2 原子原胞) | 2×2×2 | 16 | 25 s |
| Si | 3×3×3 | 54 | 80 s |
| NaCl (8 原子原胞) | 2×2×2 | 64 | 90 s |
| MgAl₂Si₄O₁₂ (14 原子原胞) | 2×2×2 | 112 | 180 s |

GPU（M3GNet 强制）通常 5-10 倍加速。

### 10.2 优化策略

#### 10.2.1 批处理

```bash
# 单进程: 10 结构 × 100s = 1000s
phonon-prediction compute -i ./10_structs/ -o ./out -j 1

# 8 并行: ~150s (≈ 6.5 倍加速，受限于共享内存)
phonon-prediction compute -i ./10_structs/ -o ./out -j 8
```

#### 10.2.2 粗网格快速筛选

```yaml
# 10 倍加速，但精度降低
phonon:
  supercell_matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # 1x1x1
  mesh: [5, 5, 5]   # 粗 16 倍
```

#### 10.2.3 跳过 PNG

```bash
phonon-prediction compute -i ... -o ... --no-plots
# 节省约 1-2 秒 / 结构
```

#### 10.2.4 跳过松弛

```bash
phonon-prediction compute -i ... -o ... --no-relax
# 仅当输入结构已是 PBE 平衡位置时
# 节省 10-60 秒 / 结构
```

### 10.3 内存与磁盘

- **内存**：单 worker ~500 MB（PyTorch + Phonopy + 缓存）
- **磁盘**：`~/.cache/matgl/` 约 50 MB（首次下载后保留）
- **输出**：单结构约 10-50 MB（含 DOS/band 数组）

---

## 11. 测试与质量保证

### 11.1 测试组织

```
tests/
├── conftest.py           # 共享 fixture
├── unit/                 # 快速单元测试（无网络）
│   ├── test_config.py
│   ├── test_io.py
│   ├── test_model.py     # 含 mock 测试 + 网络跳过慢测试
│   ├── test_phonon.py    # 含 mock 谐波计算器测试
│   ├── test_properties.py
│   ├── test_relax.py
│   └── test_output.py
└── integration/          # 慢集成测试（需网络）
    ├── test_cli.py
    └── test_parallel.py
```

### 11.2 测试运行

```bash
# 全部快速测试
pytest -m "not slow"

# 全部测试（含慢测试）
pytest

# 覆盖率
pytest --cov=src/phonon_prediction --cov-report=term-missing

# 特定模块
pytest tests/unit/test_properties.py -v
```

### 11.3 网络感知跳过

`conftest.py` 检测 `huggingface.co` 可达性：

```python
def pytest_collection_modifyitems(config, items):
    try:
        socket.create_connection(("huggingface.co", 443), timeout=1)
        network_ok = True
    except (socket.timeout, OSError):
        network_ok = False
    
    if not network_ok:
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(pytest.mark.skip(
                    reason="huggingface.co unreachable"
                ))
```

### 11.4 质量指标

| 指标 | 当前值 | 目标 |
|------|--------|------|
| 快速测试通过率 | **36/36 (100%)** | 100% |
| 慢测试通过率 | 8 跳过 (无网络) | 100%（需网络） |
| 代码覆盖率（无网络） | 65% | 70% |
| 代码覆盖率（含慢测试） | 85%+ | 85% |
| 类型注解覆盖 | 100% | 100% |
| 公开 API 文档化 | 100% | 100% |
| 端到端批量测试 | 164/164 成功，162/162 PNG | 100% |

### 11.5 CI/CD 建议

```yaml
# .github/workflows/test.yml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -e ".[dev]"
      - run: pytest -m "not slow" --cov
      - run: pytest -m slow  # 在带网络的 CI 上
```

---

## 12. 故障排查

### 12.1 常见错误

#### Q1: `ModuleNotFoundError: No module named 'phonon_prediction'`

**原因**：包未安装
**解决**：
```bash
cd M3GNet_Phonon
pip install -e .
```

#### Q2: `RuntimeError: run_mesh has to be done before run_thermal_properties.`

**原因**：`properties.compute_all()` 中调用顺序错误（v0.1.0 之前版本）
**解决**：升级到 v0.1.0+ 或手动调用 `ph.run_mesh()` 之前先 `ph.run_thermal_properties()`

#### Q3: `Connection to huggingface.co timed out`

**原因**：网络无法访问 Hugging Face
**解决**：
```bash
# 选项 A：设置镜像（已验证可用）
export HF_ENDPOINT=https://hf-mirror.com

# 选项 B：使用 huggingface-cli 预下载到本地缓存
huggingface-cli download materialyze/M3GNet-PES-MatPES-PBE-2025.2 \
  --local-dir ~/.cache/huggingface
export HF_HUB_OFFLINE=1

# 选项 C：使用其他可达模型
phonon-prediction compute -i Si.cif -o out --model-name M3GNet-MLI-2024.1.20-PES
```

#### Q4: `ValueError: Invalid CIF`

**原因**：CIF 解析错误（对称性、原子坐标）
**解决**：
- 使用 P 1 对称（无对称约束）
- 检查原子坐标是否在 [0, 1) 范围
- 检查是否有 _atom_site_fract_x/y/z 字段

#### Q5: `PREMATURE END OF FILE` 或大文件警告

**原因**：某些 CIF 文件含大量对称操作，pymatgen 解析慢
**解决**：使用 P 1 简化 CIF，或转换 POSCAR

#### Q3b: `Distance/frequency length mismatch: ... vs ...`

**原因**：`band.py` 中去重索引 bug（已修复于最新版）。
**解决**：升级到最新版本或重新跑预测。

#### Q6: 计算极慢（>10 分钟/结构）

**原因**：
- 超胞过大（>3×3×3 + 大原胞）
- Mesh 过大（>40³）
- 无 GPU 加速

**解决**：
- 减小 supercell_matrix
- 减小 mesh
- 启用 CUDA（如果可用）
- 增加 nprocs

### 12.2 性能诊断

```python
# 检查 PyTorch CUDA 可用性
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

# 检查 matgl 缓存
from pathlib import Path
cache = Path.home() / ".cache" / "matgl"
print(f"Cache exists: {cache.exists()}")
print(f"Cache size: {sum(f.stat().st_size for f in cache.rglob('*') if f.is_file()) / 1e6:.1f} MB")
```

### 12.3 调试模式

设置 Python 日志：

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# 启用 phonopy 详细日志
import phonopy
phonopy.set_log_level("DEBUG")
```

---

## 13. 扩展开发指南

### 13.1 添加新模型后端

#### 13.1.1 修改 `model.py`

```python
@lru_cache(maxsize=4)
def load_calculator(
    model_name: str = "M3GNet-MP-2021.2.8-PES",
    device: str = "auto",
):
    if model_name.startswith("CHGNet"):
        from chgnet.model.dynamics import CHGNetCalculator
        from chgnet.model.model import CHGNet
        return CHGNetCalculator(model=CHGNet.load(), device=device)
    elif model_name.startswith("MACE"):
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=model_name, device=device)
    else:
        # 默认 M3GNet
        import matgl
        from matgl.ext.ase import PESCalculator
        potential = matgl.load_model(model_name, device=device)
        return PESCalculator(potential=potential, compute_stress=True)
```

#### 13.1.2 添加新模型到 Config

```python
# config.py
@dataclass(frozen=True)
class Config:
    model_name: str = "M3GNet-MP-2021.2.8-PES"  # 可改为 "CHGNet-MPtrj-2024.4.27"
    ...
```

### 13.2 添加新声子指标

#### 13.2.1 修改 `PhononReport`

```python
@dataclass
class PhononReport:
    ...
    gruneisen_parameter: float = 0.0  # 新指标
    ...
```

#### 13.2.2 添加计算函数

```python
# properties.py
def compute_gruneisen_parameter(phonopy_obj) -> float:
    """Gruneisen = -d(ln ω)/d(ln V)."""
    # 实施：扰动 cell，计算频率变化
    ...

def compute_all(structure, phonon_data, ...):
    ...
    report.gruneisen_parameter = compute_gruneisen_parameter(ph)
    ...
```

### 13.3 添加新输出格式（HDF5、netCDF）

```python
# output.py
def write_hdf5_report(report: PhononReport, path: Path) -> None:
    import h5py
    with h5py.File(path, "w") as f:
        for key, value in report.to_dict().items():
            f.create_dataset(key, data=value)
```

### 13.4 集成到工作流（Snakemake/Nextflow）

```python
# Snakemake rule
rule phonon_prediction:
    input:
        struct="materials/{name}.cif"
    output:
        json="results/{name}/report.json",
        summary="results/{name}/summary.json"
    params:
        mesh="20,20,20",
        nprocs=1
    shell:
        "phonon-prediction compute -i {input.struct} -o results/{wildcards.name} "
        "--mesh {params.mesh} -j {params.nprocs} --no-plots"
```

### 13.5 性能分析

```python
import cProfile
import pstats
from pathlib import Path

profiler = cProfile.Profile()
profiler.enable()

# 你的代码
from phonon_prediction.io import read_structure
from phonon_prediction.phonon import build_and_compute
from phonon_prediction.model import load_calculator

s = read_structure("Si.cif")
calc = load_calculator()
data = build_and_compute(s, calc)

profiler.disable()
stats = pstats.Stats(profiler).sort_stats('cumulative')
stats.print_stats(20)
```

---

## 14. 引用与许可

### 14.1 必须引用的文献

使用本程序时，请引用以下三篇核心论文：

1. **M3GNet 原始论文**：
   Chen, C. & Ong, S. P. *A universal graph deep learning interatomic potential for the periodic table.* Nature Computational Science 2, 718–728 (2022). DOI: [10.1038/s43588-022-00349-3](https://doi.org/10.1038/s43588-022-00349-3)

2. **本程序评测的论文**：
   Loew, A., Sun, D., Wang, H.-C., Botti, S. & Marques, M. A. L. *Universal machine learning interatomic potentials are ready for phonons.* npj Computational Materials 11:178 (2025). DOI: [10.1038/s41524-025-01650-1](https://doi.org/10.1038/s41524-025-01650-1)

3. **Phonopy**：
   Togo, A. *First-principles phonon calculations with Phonopy and Phono3py.* J. Phys. Soc. Jpn. 92, 012001 (2023). DOI: [10.7566/JPSJ.92.012001](https://doi.org/10.7566/JPSJ.92.012001)

### 14.2 BibTeX 条目

```bibtex
@article{Chen2022M3GNet,
  title   = {A universal graph deep learning interatomic potential for the periodic table},
  author  = {Chen, Chi and Ong, Shyue Ping},
  journal = {Nature Computational Science},
  volume  = {2},
  pages   = {718--728},
  year    = {2022},
  doi     = {10.1038/s43588-022-00349-3}
}

@article{Loew2025UMIPs,
  title   = {Universal machine learning interatomic potentials are ready for phonons},
  author  = {Loew, Antoine and Sun, Dewen and Wang, Hai-Chen and Botti, Silvana and Marques, Miguel A. L.},
  journal = {npj Computational Materials},
  volume  = {11},
  pages   = {178},
  year    = {2025},
  doi     = {10.1038/s41524-025-01650-1}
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

### 14.3 许可

- **M3GNet_Phonon**：MIT License
- **MatGL/M3GNet**：BSD 3-Clause
- **Phonopy**：BSD 3-Clause
- **ASE**：LGPL
- **pymatgen**：MIT

### 14.4 联系方式

- **项目仓库**：`<repository>`
- **问题反馈**：GitHub Issues
- **学术合作**：miguel.marques@rub.de（论文通讯作者）

---

## 附录 A：完整 API 速查表

| 函数 / 类 | 模块 | 签名 | 描述 |
|-----------|------|------|------|
| `Config()` | config | dataclass(frozen=True) | 不可变配置 |
| `Config.from_yaml(path)` | config | classmethod | 从 YAML 加载 |
| `Config.merge_cli(**kwargs)` | config | method | CLI 覆盖 |
| `read_structure(path)` | io | function | 解析结构文件 |
| `discover_inputs(path)` | io | function | 列出结构文件 |
| `load_calculator(model_name, device)` | model | function (lru_cache) | 加载 MLIP |
| `RelaxResult` | relax | dataclass | 松弛结果（含 strategy 字段）|
| `relax_structure(...)` | relax | function | 4 策略级联几何松弛 |
| `PhononData` | phonon | dataclass | 力常数结果 |
| `build_and_compute(...)` | phonon | function | 构建声子 |
| `BandStructureData` | band | dataclass | ⭐ seekpath 能带结果 |
| `compute_band_with_seekpath(...)` | band | function | ⭐ seekpath 自动 q-path 计算 |
| `PhononReport` | properties | dataclass | 完整报告 |
| `compute_all(...)` | properties | function | 计算 9 项指标 + seekpath 能带 |
| `thz_to_kelvin(freq)` | properties | function | 单位转换 |
| `evcell_to_kjmol(E, n)` | properties | function | 能量单位转换 |
| `_count_formula_units(comp)` | properties | function | 公式单元数（GCD）|
| `compute_max_freq_K(freqs)` | properties | function | 指标 1 |
| `compute_dynamical_stability(freqs, threshold)` | properties | function | 指标 7 |
| `compute_sound_velocity_from_phonopy(ph)` | properties | function | 指标 6 |
| `write_report(report, dir, formats)` | output | function | 写单报告（JSON + 3 PNG）|
| `write_summary(reports, path)` | output | function | 写汇总 |
| `run_batch(structures, config, dir, nprocs)` | parallel | function | 批量处理 |
| `main(argv)` | cli | function | CLI 入口 |
| `build_parser()` | cli | function | 构造参数解析器 |
| `predict_batch.py` | scripts | CLI tool | ⭐ 批量预测脚本（CLI 入口）|

---

## 附录 B：术语表

| 术语 | 含义 |
|------|------|
| **uMLIP** | Universal Machine Learning Interatomic Potential，通用机器学习原子间势 |
| **MatGL** | Materials Graph Library，materialsvirtuallab 的 PyTorch 库 |
| **Phonopy** | Python 声子计算库（Togo 2023） |
| **超胞 (supercell)** | 原胞的整数倍扩展，用于有限位移法 |
| **力常数 (force constant)** | 二阶势能对位置的导数矩阵 |
| **q 网格 (mesh)** | 倒易空间的采样点 |
| **Γ 点** | 倒易空间原点 (0, 0, 0) |
| **声学支 (acoustic branch)** | ω → 0 当 q → 0 的低频模式 |
| **光学支 (optical branch)** | ω > 0 当 q → 0 的高频模式 |
| **虚频 (imaginary frequency)** | 力常数矩阵负本征值，对应不稳定 |
| **Dulong-Petit 极限** | 经典高温热容：3R ≈ 24.94 J/(K·mol) per atom |

---

*本手册版本对应 M3GNet_Phonon v0.1.0*
*最后更新：2026-07-10*
