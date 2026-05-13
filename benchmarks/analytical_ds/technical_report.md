# 球面自卷积积分（解析度评测） — 技术报告

## 1. 问题背景

### 1.1 物理与数学问题

球面自卷积积分定义为：

$$I(N,\alpha)=\int_{0}^{2\pi} d\phi \int_{0}^{\pi} d\theta \,\sin\theta\, \frac{[1-(-1)^N\cos(N\pi\cos\theta)][1-(-1)^N\cos(N\pi(\sin\theta\cos\phi\sin\alpha+\cos\theta\cos\alpha))]}{(1-\cos^2\theta)(1-(\sin\theta\cos\phi\sin\alpha+\cos\theta\cos\alpha)^2)}$$

其中 $N$ 为正整数，$\alpha \in [0, \pi]$ 为开角。

该积分可理解为球面上 zonal 函数 $f_N(x) = [1-(-1)^N\cos(N\pi x)]/(1-x^2)$ 的**自卷积**。被积函数在 $\cos\theta = \pm 1$ 和 $\sin\theta\cos\phi\sin\alpha+\cos\theta\cos\alpha = \pm 1$ 处存在可去奇点，需要解析处理。这是一个来自理论物理的开放问题，最初由论文 "Solving an Open Problem in Theoretical Physics using AI-Assisted Discovery" 研究。

### 1.2 本项目的目标

通过 AdaEvolve 在 100 轮进化中，寻找一个**数学上精确的解析或半解析公式**，同时要求：

1. **数值精度**：与高精度参考值完全吻合
2. **解析度**：解法必须包含真正的数学推导（非纯数值积分）

这与姐妹项目 `spherical_self_convolution_analytical_slope`（额外优化速度和标度行为）不同，本项目**仅关注精度和解析度**。

---

## 2. 初始代码

### 2.1 接口

候选程序必须实现：

```python
def get_solution(n: float, alpha: float) -> float
```

- **输入**：`n`（谐波数，正整数），`alpha`（开角，弧度）
- **输出**：积分值 $I(N, \alpha)$（float）

### 2.2 初始实现

初始程序使用 **Method 2（Gaussian Integral Lifting）**：

1. 将被积函数的分子展开为 Taylor 级数，得到系数 $d_{2k}$
2. 通过 SymPy 对高斯积分核 $\exp[(\lambda^2 + \mu^2 + 2\lambda\mu\cos\alpha)/4]$ 求高阶混合偏导，反解矩阵元 $J_{2k,2j}(\alpha)$
3. 截断求和：$I(N,\alpha) \approx \sum_{k,j=0}^{K} d_{2k} d_{2j} J_{2k,2j}(\alpha)$

**初始代码的问题**：
- SymPy 符号求导极慢（高阶偏导需要秒级时间）
- 截断阶数受限于计算时间（$K \leq 10$），精度不足
- accuracy_score ≈ 0.16（与参考值差距很大）
- 但 analytical_score = 1.0（通过了 LLM 的解析解审查）

---

## 3. 评测数据集

### 3.1 数据来源

数据集文件为 `dataset/figure1_120point_84plus_n20_n30_n40.json`，共 **120 个测试点**。

参考值（`reference_value`）由 `method6_gegenbauer.py` 使用 mpmath 高精度（80+ 位有效数字）自适应截断计算生成。该方法实现了论文中的 Gegenbauer/球 Bessel 方法。

### 3.2 数据分布

| $N$ | 样本数 | $\alpha$ 范围 |
|:---:|:---:|:---|
| 1, 2, 3, 5, 8, 10, 15 | 各 12 个 | $[0.13, 3.01]$ |
| 20, 30, 40 | 各 12 个 | $[0.13, 3.01]$ |

- 共 10 个 $N$ 值，每个配 12 个 $\alpha$ 角
- $\alpha \in [0.1309, 3.0107]$，覆盖 $(0, \pi)$ 的主要范围
- $N$ 从 1 到 40，测试不同尺度下的行为

---

## 4. 评价指标详解

### 4.1 评估流程（级联评估）

评估分为两个阶段：

**Stage 1 — 解析解资格审查**：使用 LLM（Claude Sonnet 4.6）判断候选代码是否为解析/半解析方法。判定标准：

- **通过（"是"）**：解析递推方法、半解析方法（谱方法、级数展开、正交多项式等）
- **不通过（"不是"）**：纯数值积分（quad、蒙特卡洛）、神经网络/拟合

不通过的程序直接淘汰，所有指标归零。

**Stage 2 — 完整评估**：对 120 个测试点逐一运行候选程序，计算精度分和解析度分。

### 4.2 accuracy_score — 数值精度分

对每个测试点计算**对称相对误差**：

$$\text{error}_i = \begin{cases} 0 & \text{if } |p_i| + |r_i| < 10^{-12} \\ \frac{|p_i - r_i|}{|p_i| + |r_i|} & \text{otherwise} \end{cases}$$

$$\text{accuracy\_score} = 1 - \frac{1}{N}\sum_{i=1}^{N} \text{error}_i$$

- $p_i$ = 候选程序输出，$r_i$ = 参考值
- 失败/超时样本的 $\text{error}_i = 1$
- 完美匹配 = 1.0，完全不匹配 = 0.0
- 特点：对预测值和参考值**对称**，稳定处理接近零的数值

### 4.3 analytical_score — 解析度分数

使用 LLM 对候选代码进行多维度评分：

**五个评分维度（每个 0-2 分，基础总分 0-10）**：

| 维度 | 满分 | 含义 |
|:---|:---:|:---|
| analytical_depth | 2 | 解析推导深度（变量变换、正交展开、递推、卷积定理等） |
| singularity_handling | 2 | 奇点解析处理（$e_1=\pm1$, $e_2=\pm1$ 的可去奇点是否解析处理） |
| closed_form_degree | 2 | 闭式程度（闭式表达式/精确收敛级数 vs 纯数值积分） |
| mathematical_rigor | 2 | 数学严谨性（推导链、归一化、边界条件的自洽性） |
| innovation_elegance | 2 | 创新优雅性 |

**扣分规则**：
- 纯数值积分（quad）作为核心：-4
- 蒙特卡洛/神经网络/拟合：-4
- 未处理奇点：-1
- 丢弃归一化因子：-1

**最终解析度分数**：

$$\text{analytical\_score} = \frac{\max(0,\; \sum \text{维度分} - \text{扣分})}{10}$$

取值 $[0, 1]$。LLM 返回的 `final_score` 如果在 $[0,1]$ 内则优先使用，否则用公式计算。

### 4.4 combined_score — 综合评分

$$\text{combined\_score} = 0.7 \times \text{accuracy\_score} + 0.3 \times \text{analytical\_score}$$

| 权重 | 指标 | 说明 |
|:---:|:---|:---|
| **70%** | accuracy_score | 数值精度，与参考值的吻合程度 |
| **30%** | analytical_score | 解析度，数学推导的严谨性和闭式程度 |

---

## 5. 演化轨迹

### 5.1 全局指标演化

| Checkpoint | combined | accuracy | analytical |
|:---:|:---:|:---:|:---:|
| 10 | 0.4149 | 0.1641 | **1.0000** |
| 20 | 0.4149 | 0.1641 | 1.0000 |
| **30** | **0.7900** | **1.0000** | **0.3000** |
| **40** | **0.8500** | 1.0000 | **0.5000** |
| **50** | **0.9700** | 1.0000 | **0.9000** |
| **60** | **1.0000** | 1.0000 | **1.0000** |
| 70 | 1.0000 | 1.0000 | 1.0000 |
| 80 | 1.0000 | 1.0000 | 1.0000 |
| 90 | 1.0000 | 1.0000 | 1.0000 |
| 100 | 1.0000 | 1.0000 | 1.0000 |

### 5.2 演化阶段分析

**阶段一（第 1–20 轮）：高解析度、低精度**

- analytical = 1.0，但 accuracy = 0.16
- 保留的是初始程序（Method 2：Taylor 展开 + SymPy 求导）
- 方法本质是解析的，但截断阶数不足导致精度很差
- combined = 0.41（被 70% 的低精度严重拖累）

**阶段二（第 30 轮）：精度飞跃、解析度骤降**

- accuracy 从 0.16 跳升到 **1.0**（完美匹配参考值）
- analytical 从 1.0 降到 **0.3**
- LLM 发现了一个数值精度很高的方法，但 LLM 评审认为解析度不够
- 这反映了 accuracy 和 analytical 两个目标的张力

**阶段三（第 40–60 轮）：逐步提升解析度**

- accuracy 维持 1.0
- analytical 从 0.3 → 0.5 → 0.9 → **1.0**
- LLM 在保持数值精度的同时，逐步改进了数学推导的严谨性
- 第 60 轮达到了完美的 combined = 1.0

**阶段四（第 60–100 轮）：完美稳定**

- 三个指标全部为 1.0，持续 40 轮没有变化
- 进化算法无法再找到改进空间

### 5.3 指标间的权衡

演化过程中出现了一个典型的多目标优化特征：

| 阶段 | accuracy | analytical | 说明 |
|:---:|:---:|:---:|:---|
| 初期 | 0.16 | 1.0 | 解析但不够精确 |
| 第30轮 | 1.0 | 0.3 | 精确但不够解析 |
| 第60轮 | 1.0 | 1.0 | 两者兼得 |

这说明进化搜索先找到了一个"策略跳跃"（新方法使精度满分），然后在此基础上逐步补足了解析度。

---

## 6. 优化后的算法分析

### 6.1 最优程序（Checkpoint 100，177 行）

最优程序使用 **Legendre-Gegenbauer 展开 + 球 Bessel 函数闭式系数**：

#### 核心数学框架

1. **Gegenbauer 系数（闭式公式）**：

$$b_{2m} = -\frac{(N\pi)(-1)^{N+m}\, j_{2m+1}(N\pi)\,(4m+3)}{(2m+1)(2m+2)}$$

其中 $j_{2m+1}$ 是球 Bessel 函数——这是通过**复围道积分 + 留数定理**推导的闭式表达式，无需数值积分。

2. **Legendre 系数（尾恒等式）**：

$$c_{2j} = (4j+1) \sum_{m=j}^{\infty} b_{2m}$$

锚定值 $c_0 = \text{Cin}(2N\pi)/2$，其中 Cin 是广义余弦积分：$\text{Cin}(z) = \gamma + \ln z - \text{Ci}(z)$

3. **积分重建**：

$$I(N,\alpha) = 4\pi \sum_{j=0}^{J} \frac{c_{2j}^2}{4j+1} P_{2j}(\cos\alpha)$$

使用 Kahan 求和保证数值稳定性。

#### 奇点处理

在 $x = \pm 1$ 处用 L'Hôpital 极限：

$$\lim_{x\to\pm 1} f_N(x) = \frac{(N\pi)^2}{4}[1 - (-1)^N \cos(N\pi x)]$$

#### 自适应截断

```python
if N <= 5:    n_terms = 80
elif N <= 15: n_terms = 100
elif N <= 40: n_terms = 120
else:         n_terms = 150
```

### 6.2 与初始代码的对比

| 方面 | 初始代码 | 优化后 |
|:---|:---|:---|
| 方法 | Taylor 展开 + SymPy 符号求导 | Legendre-Gegenbauer + 球 Bessel 闭式系数 |
| 系数来源 | SymPy 高阶偏导（慢，有限截断） | `spherical_jn()` + `mpmath.ci()`（闭式，精确） |
| accuracy | 0.164 | **1.000** |
| analytical | 1.0 | **1.0** |
| combined | 0.415 | **1.000** |
| 代码量 | 103 行 | 177 行 |

### 6.3 优势

1. **数学上精确**：所有系数都是闭式表达（球 Bessel 函数 + 余弦积分），无数值积分
2. **数值上完美**：accuracy = 1.0，120 个测试点与 mpmath 参考值完全吻合
3. **解析度满分**：LLM 审查给出所有维度最高分（复分析推导、奇点处理、闭式程度等）
4. **通过了"禁止方法"约束**：系统 prompt 禁止使用 Gegenbauer 辅助基展开的特定方法，但 LLM 自主发现了通过复围道积分 + 留数定理推导系数的等价路径
5. **数值稳定**：使用 Kahan 求和，高阶 Legendre 多项式通过 SciPy 的 `eval_legendre` 计算

### 6.4 劣势与局限

1. **依赖 mpmath**：余弦积分 $\text{Ci}(z)$ 使用 `mpmath.ci()` 计算，引入了任意精度库依赖
2. **float64 精度天花板**：虽然球 Bessel 函数是闭式的，但 `spherical_jn` 在 float64 精度下，对于大 $N$（$N > 40$）可能出现精度损失
3. **尾求和的截断**：理论上是 $\sum_{m=j}^{\infty}$ 的无穷求和，实际截断到 80-150 项。对于极大的 $N$，可能需要更多项
4. **速度不是优化目标**：本项目不评测速度（与姐妹项目不同），最优程序对每个 $(N, \alpha)$ 都重新计算全部系数，无缓存
5. **未测试更大 $N$**：测试集最大 $N = 40$，对于 $N > 40$ 的行为未经验证

---

## 7. 总结

经过 100 轮 AdaEvolve 优化，算法从"Taylor + SymPy 求导"（accuracy=0.16, analytical=1.0）演化为"Legendre-Gegenbauer + 球 Bessel 闭式系数"（accuracy=1.0, analytical=1.0），combined_score 从 0.415 提升到 **1.000**。

关键转折发生在第 30 轮：LLM 自主发现了基于 Legendre 级数展开的新数学框架，使精度一跃达到满分。此后 30 轮的优化专注于提升该方法的解析度评分——从 0.3 逐步补强到 1.0。最终得到的算法在数学严谨性和数值精度上都达到了满分，是一个真正意义上的**闭式解析解**。
