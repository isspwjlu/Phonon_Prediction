# Phonon_Prediction 技术手册

**版本**：0.2.0
**最后更新**：2026-07-10

## 1. 项目结构

```
Phonon_Prediction/
├── README.md
├── MANUAL.md
├── pyproject.toml
├── configs/
├── examples/
├── models/                ← 本地模型文件
├── scripts/predict_batch.py
├── src/                   ← flat 布局，所有模块直接放置
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── io.py
│   ├── model.py           ← 5 个 MLIP 后端注册
│   ├── relax.py           ← 多策略几何松弛
│   ├── phonon.py          ← Phonopy 力常数
│   ├── band.py            ← seekpath 自动能带
│   ├── properties.py      ← 9 项声子指标
│   ├── output.py          ← JSON + PNG 输出
│   └── parallel.py        ← 多进程批处理
└── tests/                 ← 36 unit + 8 integration 测试
```

## 2. 5 个后端 (model.py)

```python
from src.model import load_calculator, list_backends, default_models

print(list_backends())
# ['m3gnet', 'orb', 'sevennet', 'mattersim', 'mace']

calc = load_calculator(backend='orb', device='cuda')
```

后端安装：
```bash
pip install matgl orb-models sevennet mattersim mace-torch
```

## 3. CLI

```bash
python -m src.cli compute -i examples/Si.cif -o ./out
python scripts/predict_batch.py -i ./materials/ -o ./results -j 4
```

参数：-i, -o, --backend, --model, --device, -j/--nprocs, --mesh, --displacement, --fmax, --steps, --no-relax, --no-plots

## 4. Python API

```python
from src.io import read_structure
from src.model import load_calculator
from src.relax import relax_structure
from src.phonon import build_and_compute
from src.properties import compute_all
from src.output import write_report

calc = load_calculator(backend='m3gnet')
s = read_structure("Si.cif")
relaxed = relax_structure(s, calc, fmax=0.005)
data = build_and_compute(relaxed.structure, calc, mesh=(20, 20, 20))
report = compute_all(relaxed.structure, data, relax_energy_eV=relaxed.energy, relax_volume_A3=relaxed.structure.lattice.volume)
print(f"Max freq: {report.max_freq_K:.1f} K, stable: {report.dynamically_stable}")
write_report(report, "output/Si")
```

## 5. 9 项声子指标

1. max_freq (K), 2. entropy (J/K/mol), 3. free_energy (kJ/mol), 4. heat_capacity (J/K/mol), 5. phonon_dos, 6. avg_sound_velocity (m/s), 7. dynamically_stable (bool), 8. phonon_band (THz), 9. force_constants (eV/A^2)

## 6. 实测验证（20 个材料）

| 后端 | 结果 | 耗时 | Matbench |
|------|------|------|----------|
| M3GNet | 20/20 | 115s | #40 |
| ORB v3 | 20/20 | 208s | #11 |
| SevenNet | 20/20 | 311s | #33 |
| MatterSim | 需 Python 3.12+ | - | #21 |
| MACE | PyTorch DLL 问题 | - | #38 |

## 7. 常见问题

**Q: ORB "Unknown precision: float32"**  
A: ORB 0.5+ 用 "float32-high"（已修复）。

**Q: ORB "KeyError: 'default'"**  
A: head key 改为 "energy"（已修复）。

**Q: torch._dynamo 错误**  
A: `model.py` 已设置 `torch._dynamo.config.suppress_errors = True`。

## 8. 引用

详见 README.md。
