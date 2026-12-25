# 单目标优化算法：开普勒优化算法（KOA）学习笔记

最近整理了一下 **开普勒优化算法（Kepler Optimization Algorithm, KOA）** 的论文与核心模型。它是 Mohamed Abdel-Basset 等人于 2023 年发表在 *Knowledge-Based Systems* 上的一种基于物理规律的元启发式算法：

> Abdel-Basset M, Mohamed R, Azeem S A A, et al. *Kepler optimization algorithm: A new metaheuristic algorithm inspired by Kepler's laws of planetary motion*. Knowledge-Based Systems, 2023, 268: 110454. DOI: [`10.1016/j.knosys.2023.110454`](https://doi.org/10.1016/j.knosys.2023.110454)

---

## 一、核心直觉：开普勒三定律怎么映射到寻优

KOA 把单目标优化过程抽象为“行星绕太阳公转”的动力学系统：

- **太阳（$X_S$）**：当前找到的全局最优解，作为引力中心引导整个种群收敛。
- **行星（$X_i$）**：种群中的各个候选解，质量由适应度决定，在引力与轨道速度的共同作用下移动。

开普勒行星运动三定律在算法里的对应关系可以概括为：

| 物理定律 | 物理含义 | KOA 中的优化映射 |
| :--- | :--- | :--- |
| **第一定律（椭圆轨道定律）** | 行星沿椭圆轨道运行，太阳位于一个焦点上 | 每个候选解围绕当前最优解在动态变化的椭球区域内搜索，轨道偏心率 $e_i$ 决定搜索轨迹的扁平程度 |
| **第二定律（面积速度守恒）** | 靠近太阳时速度快，远离太阳时速度慢 | 根据行星与太阳的归一化距离 $\overline{R_i}$ 切换速度更新策略：近太阳侧重局部精细开发，远太阳侧重全局大步探索 |
| **第三定律（调和定律）** | 半长轴立方与周期平方成正比（$a^3 \propto T^2$） | 通过轨道周期 $T_i$ 与时变引力常数 $\mu(t)$ 自适应计算半长轴 $a_i(t)$，动态调节不同迭代阶段的搜索尺度 |

整体迭代流程如下：

```mermaid
flowchart TD
    A["初始化种群位置 X、偏心率 e、轨道周期 T"] --> B["评估初始适应度，确定太阳 Sun_Pos"]
    B --> C{"评估次数 t < Tmax ?"}
    C -- 否 --> Z["输出最优解 Sun_Pos 与收敛曲线"]
    C -- 是 --> D["计算时变引力常数 μ(t)、距离 R、质量 Ms/m、引力 Fg、半长轴 a1"]
    D --> E{"随机分支: rand < rand ?"}
    E -- 是 --> F["Step 6: 距离调节分支（绕三点均值 Xm 局部开发）"]
    E -- 否 --> G["Step 3–5: 计算轨道速度 V（按归一化距离分段）+ 方向扰动 f + 引力位置更新"]
    F --> H["越界处理（随机重置或边界截断）"]
    G --> H
    H --> I["Step 7: 评估新解并执行精英保留（变优才接受）"]
    I --> J["更新全局最优与收敛曲线，t = t + 1"]
    J --> C
```

---

## 二、数学模型

以最小化问题为例，设种群规模为 $N$，问题维度为 $D$，最大函数评估次数为 $T_{\max}$。

### 1. 初始化（Eq. 4–5）

在搜索边界 $[lb, ub]$ 内均匀初始化每颗行星的位置 $X_i$，并随机生成轨道偏心率 $e_i$ 和轨道周期 $T_i$：

$$
e_i \sim U(0, 1), \qquad T_i = |r_n|, \quad r_n \sim \mathcal{N}(0, 1)
$$

### 2. 距离、质量与万有引力（Eq. 6–9, 11–12, 24）

每轮迭代开始时，先计算行星与太阳的欧氏距离 $R_i(t) = \|X_S(t) - X_i(t)\|_2$，以及当前最差适应度 $f_{\text{worst}}(t) = \max_k f(X_k)$。

太阳质量 $M_s$ 和行星质量 $m_i$ 按适应度相对差值归一化得到：

$$
M_s = r_2 \cdot \frac{f(X_S) - f_{\text{worst}}}{\sum_{k=1}^{N}\left(f(X_k) - f_{\text{worst}}\right)}, \qquad
m_i = \frac{f(X_i) - f_{\text{worst}}}{\sum_{k=1}^{N}\left(f(X_k) - f_{\text{worst}}\right)}
$$

万有引力常数 $\mu(t)$ 随评估进度指数衰减，用来实现前期大范围探索、后期精细收敛：

$$
\mu(t) = \mu_0 \exp\!\left(-\lambda \frac{t}{T_{\max}}\right)
$$

对 $R_i, M_s, m_i$ 做线性 $[0, 1]$ 归一化（记为 $\overline{R_i}, \overline{M_s}, \overline{m_i}$）后，计算太阳对第 $i$ 颗行星的引力：

$$
F_{g_i}(t) = e_i \cdot \mu(t) \cdot \frac{\overline{M_s} \cdot \overline{m_i}}{\overline{R_i}^2 + \varepsilon} + r_1
$$

### 3. 轨道半长轴与速度计算（Eq. 13–23）

由开普勒第三定律计算第 $i$ 颗行星的椭圆轨道半长轴：

$$
a_i(t) = r_3 \left[ T_i^2 \cdot \frac{\mu(t)(M_s + m_i)}{4\pi^2} \right]^{1/3}
$$

再结合活力公式（vis-viva equation）构造速度基准系数：

$$
L_i = \sqrt{\mu(t)(M_s + m_i)\left|\frac{2}{R_i(t) + \varepsilon} - \frac{1}{a_i(t) + \varepsilon}\right|}
$$

随后根据行星离太阳的归一化距离 $\overline{R_i}$ 分两种情况计算轨道速度 $V_i(t)$（其中 $f \in \{-1, +1\}$ 等概率随机取值，用于切换方向避免陷入局部最优；$a, b$ 为随机选取的种群索引；$\vec{U}, \vec{U}_1$ 为随机二值掩码向量）：

- **靠近太阳（$\overline{R_i} < 0.5$）**：利用多点差分项增强局部搜索能力

$$
V_i(t) = \vec{l} \odot \left(2 r_4 X_i - X_a\right) + \vec{l}_1 \odot \left(X_b - X_a\right) + (1 - \overline{R_i}) f \cdot \vec{U}_1 \odot \vec{r}_5 \odot (ub - lb)
$$

- **远离太阳（$\overline{R_i} \ge 0.5$）**：放大探索步长，保持种群多样性

$$
V_i(t) = r_4 L_i (X_a - X_i) + (1 - \overline{R_i}) f \cdot U_2 \cdot \vec{r}_5 \odot (r_6 \cdot ub - lb)
$$

### 4. 位置更新与太阳距离调节（Eq. 25–29）

每次更新行星位置时，算法以相同概率在两条分支间二选一：

1. **引力 + 轨道速度更新（探索与引导）**：

$$
X_i(t+1) = X_i(t) + f \cdot V_i(t) + \left(F_{g_i}(t) + |r_n|\right) \vec{U} \odot \left(X_S(t) - X_i(t)\right)
$$

2. **太阳距离自适应调节（局部开发）**：引入周期衰减参数 $a_2 \in [-2, -1]$（在 $T_c$ 个周期内循环递减）和自适应因子 $h = e^{-\eta r_n}$，围绕当前解、最优解和随机解的三点均值 $X_m = \frac{X_b + X_S + X_i}{3}$ 进行收缩搜索：

$$
X_i(t+1) = X_i(t) \odot \vec{U}_1 + \left(X_m + h \cdot (X_m - X_a)\right) \odot (1 - \vec{U}_1)
$$

### 5. 越界处理与精英保留（Eq. 30）

- **越界处理**：随机在“越界维度重新随机初始化”和“直接截断到 $[lb, ub]$ 边界”两种方式中切换。
- **精英保留**：采用逐个体贪心保留策略——只有当新位置 $X_i(t+1)$ 的适应度严格优于旧位置 $X_i(t)$ 时才接受更新，否则回退原位置，避免优质个体被大步长扰动破坏。

---

## 三、性能特点与使用体会

结合原文献的实验报告和自己复现后实测下来的感受，KOA 有几个比较鲜明的特点：

1. **擅长复杂非线性与高维问题**：
   - 原文献在 CEC 2014 / 2017 / 2022 以及 8 个工程约束问题（如光伏双二极管参数估计、压力容器最小重量设计等）上做了对比，在 30 维 Rastrigin、100 维 Zakharov 及高度非凸的复合函数上收敛速度和精度都比较突出。
2. **简单问题没必要杀鸡用牛刀**：
   - KOA 单步迭代涉及的向量运算、归一化与分支公式较多。如果只是求解低维简单凸函数，计算开销比传统启发式算法或梯度法偏高，效果优势也不明显。
3. **为什么要单独实现 Python 版本**：
   - 论文官方提供的是 MATLAB 实现，且依赖自行编译 CEC C++/MEX 文件，复现门槛较高。本仓库依据原论文数学模型独立实现了纯 Python + NumPy 版本，封装为通用目标函数接口，开箱即用。

---

## 四、Python 独立实现与实测记录

核心代码位于仓库根目录 [`koa/optimizer.py`](../koa/optimizer.py)，测试函数位于 [`koa/benchmarks.py`](../koa/benchmarks.py)。

### 快速调用示例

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

print("最优值:", result.best_score)
print("最优解:", result.best_position)
```

### 基准测试实测数据（10 维，$N = 25$，$T_{\max} = 15000$，独立运行 3 次）

| 测试函数 | 类型 | 最优值（Best） | 均值（Mean） | 标准差（Std） | 平均耗时（s） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Sphere | 单峰 | `1.6238e-21` | `9.2326e-21` | `6.3153e-21` | 0.1513 |
| Rastrigin | 多峰 | `1.4210e-03` | `3.5290e-01` | `4.7836e-01` | 0.1702 |
| Zakharov | 单峰 | `1.1408e-10` | `3.9233e-10` | `2.6048e-10` | 0.1746 |
| Rosenbrock | 非凸狭谷 | `2.5143e+00` | `3.3895e+00` | `7.4749e-01` | 0.1796 |
| Ackley | 多峰 | `1.0606e-10` | `1.7105e-10` | `4.8786e-11` | 0.1730 |
| Griewank | 多峰 | `0.0000e+00` | `3.3238e-02` | `4.0234e-02` | 0.1756 |
| Schwefel | 欺骗性多峰 | `5.0625e-04` | `3.9564e+01` | `5.5947e+01` | 0.1783 |

![KOA 10 维基准收敛曲线](assets/koa_benchmarks_d10.svg)

> 后续如果要对接自己的工程优化目标函数，直接替换 `my_objective` 并按变量范围传入 `lb` / `ub` 向量即可；如果有约束条件，可以在目标函数里叠加惩罚项处理。
