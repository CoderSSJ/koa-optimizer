# koa-optimizer

开普勒优化算法（Kepler Optimization Algorithm, KOA）的学习笔记与 Python 实现。

- 原理与公式笔记：[docs/koa-notes.md](docs/koa-notes.md)
- 依赖：Python 3.9+、`numpy`

## 目录结构

```text
koa-optimizer/
├── docs/
│   ├── koa-notes.md               # 算法原理与数学模型笔记
│   └── assets/
│       └── koa_benchmarks_d10.svg # 10 维基准测试收敛曲线
├── koa/
│   ├── __init__.py
│   ├── optimizer.py               # KOA 核心实现
│   ├── benchmarks.py              # 7 个单目标测试函数
│   └── plotting.py                # 收敛曲线 SVG 导出
├── tests/
│   └── test_koa.py                # 单元测试
├── main.py                        # 命令行入口
├── requirements.txt
└── LICENSE
```

## 使用方式

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行测试函数

```bash
# 运行全部 7 个内置测试函数，收敛曲线输出至 outputs/
python3 main.py

# 指定测试函数、维度、种群规模、最大评估次数与运行次数
python3 main.py --benchmark rastrigin --dim 30 --pop-size 30 --max-evals 50000 --runs 5
```

内置测试函数：`sphere`、`rastrigin`、`zakharov`、`rosenbrock`、`ackley`、`griewank`、`schwefel`（传入 `all` 运行全部）。

### 调用自定义目标函数

```python
import numpy as np
from koa import optimize_koa

def objective(x: np.ndarray) -> float:
    return float(np.sum((x - 2.0) ** 2))

result = optimize_koa(
    objective=objective,
    dim=10,
    lb=-10.0,
    ub=10.0,
    pop_size=25,
    max_evals=10000,
    maximize=False,
    seed=42,
)

print(result.best_score, result.best_position)
```

### 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```

## 基准测试结果

执行 `python3 main.py --dim 10 --runs 3 --max-evals 15000`（`pop_size=25`）：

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

## 参考论文

Abdel-Basset, M., Mohamed, R., Azeem, S. A. A., Jameel, M., & Abouhawwash, M. (2023). *Kepler optimization algorithm: A new metaheuristic algorithm inspired by Kepler's laws of planetary motion*. Knowledge-Based Systems, 268, 110454. DOI: [`10.1016/j.knosys.2023.110454`](https://doi.org/10.1016/j.knosys.2023.110454)

## License

[MIT](LICENSE)
