# KOA Optimizer（开普勒优化算法学习笔记与 Python 实现）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)

个人学习 **开普勒优化算法（Kepler Optimization Algorithm, KOA）** 时整理的原理笔记与独立 Python 实现。代码仅依赖 `numpy`，内置 7 个经典单目标基准函数、单元测试以及零依赖 SVG 收敛曲线绘制，克隆后即可直接运行。

- 详细算法原理、公式推导与实测记录见：[docs/koa-notes.md](docs/koa-notes.md)

## 项目特性

- **忠实复现论文数学模型**：严格对应原论文 Eq.(4)–Eq.(30)，并修复了引力常数 $\mu(t)$ 与速度缩放因子同名覆盖、种群收敛除零 `NaN` 与指数溢出等数值边界问题。
- **开箱即用、极简依赖**：仅需 `numpy`，内置纯 Python 半对数 SVG 绘图器，不强制安装 `matplotlib` 或编译 CEC C++/MEX 扩展。
- **通用优化接口**：支持最小化 / 最大化切换、标量或逐维向量边界、固定随机种子复现。

## 目录结构

```text
koa-optimizer/
├── docs/
│   ├── koa-notes.md                    # KOA 原理学习笔记、公式推导与实测总结
│   └── assets/
│       └── koa_benchmarks_d10.svg      # 10 维基准测试收敛曲线示例
├── koa/
│   ├── __init__.py                     # 公共 API 导出
│   ├── optimizer.py                    # KOA 核心优化器实现
│   ├── benchmarks.py                   # 7 个常用单目标基准测试函数
│   └── plotting.py                     # 零依赖半对数 SVG 收敛曲线绘图
├── tests/
│   └── test_koa.py                     # 单元测试
├── main.py                             # 命令行演示入口
├── requirements.txt                    # 依赖声明（numpy）
└── LICENSE                             # MIT 开源协议
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行基准测试演示

```bash
# 运行全部 7 个内置基准测试函数并在 outputs/ 生成收敛曲线
python3 main.py

# 自定义测试函数、维度与评估预算（例如 30 维 Rastrigin）
python3 main.py --benchmark rastrigin --dim 30 --pop-size 30 --max-evals 50000 --runs 5
```

可选基准函数：`sphere`、`rastrigin`、`zakharov`、`rosenbrock`、`ackley`、`griewank`、`schwefel`（或 `all`）。

### 3. 在代码中使用自定义目标函数

```python
import numpy as np
from koa import optimize_koa

def my_objective(x: np.ndarray) -> float:
    return float(np.sum((x - 2.0) ** 2))

result = optimize_koa(
    objective=my_objective,
    dim=10,
    lb=-10.0,          # 支持标量或长度为 dim 的向量
    ub=10.0,
    pop_size=25,
    max_evals=10000,
    maximize=False,    # 设为 True 可直接求解最大化问题
    seed=42,
)

print("Best score:", result.best_score)
print("Best position:", result.best_position)
```

### 4. 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```

## 10 维基准实测示例

`python3 main.py --dim 10 --runs 3 --max-evals 15000`（$N = 25$）：

| Benchmark | Dim | Best | Mean | Std | AvgTime(s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Sphere | 10 | `1.6238e-21` | `9.2326e-21` | `6.3153e-21` | 0.1513 |
| Rastrigin | 10 | `1.4210e-03` | `3.5290e-01` | `4.7836e-01` | 0.1702 |
| Zakharov | 10 | `1.1408e-10` | `3.9233e-10` | `2.6048e-10` | 0.1746 |
| Rosenbrock | 10 | `2.5143e+00` | `3.3895e+00` | `7.4749e-01` | 0.1796 |
| Ackley | 10 | `1.0606e-10` | `1.7105e-10` | `4.8786e-11` | 0.1730 |
| Griewank | 10 | `0.0000e+00` | `3.3238e-02` | `4.0234e-02` | 0.1756 |
| Schwefel | 10 | `5.0625e-04` | `3.9564e+01` | `5.5947e+01` | 0.1783 |

![KOA Convergence Curves](docs/assets/koa_benchmarks_d10.svg)

## 参考文献

> Abdel-Basset, M., Mohamed, R., Azeem, S. A. A., Jameel, M., & Abouhawwash, M. (2023).
> *Kepler optimization algorithm: A new metaheuristic algorithm inspired by Kepler's laws of planetary motion*.
> Knowledge-Based Systems, 268, 110454.
> DOI: [`10.1016/j.knosys.2023.110454`](https://doi.org/10.1016/j.knosys.2023.110454)

## 开源协议

本仓库中的原创学习笔记与 Python 实现采用 [MIT License](LICENSE) 开源。
