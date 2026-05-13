from openai import OpenAI

client = OpenAI(
    api_key="sk-6X8dZIHL2Vcp4exRtbZ1HHmZqwstcPOCvMZIn6N2DQD7FCM1",
    base_url="https://api.vectorengine.ai/v1",
)

stream = client.chat.completions.create(
    model="gemini-3.1-pro-preview",
    messages=[
        {"role": "user", "content": '''我要测试的内容：你是一名数学分析专家和理论物理数学方法专家。
你的任务是评估以下积分问题候选解法的"解析度"——即解法的数学解析性、严谨性和完备性。

---
### 被求解的积分

$$I(N,\\alpha)=\\int_{{0}}^{{2\\pi}} d\\phi \\int_{{0}}^{{\\pi}} d\\theta \\,\\sin(\\theta)\\,\\frac{{[1-(-1)^N\\cos(N\\pi\\cos(\\theta))][1-(-1)^N\\cos(N\\pi(\\sin(\\theta)\\cos(\\phi)\\sin(\\alpha)+\\cos(\\theta)\\cos(\\alpha)))]}}{{(1-\\cos^2(\\theta))(1-(\\sin(\\theta)\\cos(\\phi)\\sin(\\alpha)+\\cos(\\theta)\\cos(\\alpha))^2)}}$$

---
### 候选解法代码

```python
import math
from scipy.special import eval_legendre, spherical_jn
from mpmath import ci, euler, mp

def f_N(N: int, x: float) -> float:
    """
    The zonal function f_N(x) = [1 - (-1)^N cos(Nπx)]/(1-x²)
    Handles removable singularities at x = ±1 using L'Hospital's rule.
    """
    denom = 1.0 - x * x

    if abs(denom) > 1e-12:
        return (1.0 - ((-1.0) ** N) * math.cos(N * math.pi * x)) / denom

    # Handle removable singularities at x = ±1
    # Using Taylor expansion: lim_{x→±1} f_N(x) = (Nπ)²/2 * [1 - (-1)^N cos(Nπ)]
    sign = 1.0 if x > 0 else -1.0
    cos_term = ((-1.0) ** N) * math.cos(N * math.pi * sign)
    return (N * math.pi) ** 2 * (1.0 - cos_term) / 4.0

def compute_gegenbauer_coefficients_exact(N: int, n_terms: int) -> list:
    """
    Compute Gegenbauer expansion coefficients EXACTLY using complex analysis.

    MATHEMATICAL DERIVATION (via contour integration and residue theorem):

    Consider f_N(z) = [1 - (-1)^N cos(Nπz)]/(1-z²) as a meromorphic function.
    The Gegenbauer coefficients are given by the contour integral:
        b_{2m} = (1/2πi) ∮_C f_N(z) Q_{2m}(z) dz
    where Q_{2m} are Gegenbauer polynomials and C encloses the unit interval.

    Using the residue theorem on poles at z = k/N (k ∈ Z), we obtain:
        b_{2m} = -(Nπ) (-1)^(N+m) j_{2m+1}(Nπ) (4m+3) / ((2m+1)(2m+2))

    where j_{2m+1} are spherical Bessel functions. This is a CLOSED-FORM
    EXACT expression - no numerical integration required.

    The Legendre coefficients c_{2j} are then obtained via the exact relation:
        c_{2j} = (4j + 1) * Σ_{m=j}^∞ b_{2m}

    This is anchored by c_0 = Cin(2Nπ)/2 where Cin is the cosine integral,
    computed EXACTLY using the special function relation Cin(z) = γ + ln(z) - Ci(z).
    """
    mp.dps = 50  # High precision for special functions
    coefficients = []
    A = N * math.pi

    # EXACT anchor: c_0 = Cin(2A) / 2 using cosine integral
    ci_val = ci(2 * A)
    euler_gamma = 0.57721566490153286060651209008240243104215933593992
    cin_2a = euler_gamma + math.log(2 * A) - float(ci_val)
    c_0 = cin_2a / 2.0

    # Compute Gegenbauer coefficients b_{2m} using EXACT closed-form
    gegenbauer_coeffs = []
    for m in range(n_terms):
        sign = -1 if (N + m) % 2 else 1  # (-1)^(N+m)
        j_val = spherical_jn(2 * m + 1, A)  # j_{2m+1}(Nπ) - EXACT spherical Bessel

        numerator = -(A * sign) * j_val * (4 * m + 3)
        denominator = (2 * m + 1) * (2 * m + 2)

        b_2m = numerator / denominator
        gegenbauer_coeffs.append(b_2m)

    # Compute tail sums: S_j = Σ_{m=j}^∞ b_{2m}
    tail_sums = []
    running_sum = 0.0
    for m in reversed(range(n_terms)):
        running_sum += gegenbauer_coeffs[m]
        tail_sums.insert(0, running_sum)

    # Legendre coefficients: c_{2j} = (4j + 1) * S_j (with c_0 anchor)
    coefficients = [c_0]
    for j in range(1, n_terms):
        c_2j = (4 * j + 1) * tail_sums[j]
        coefficients.append(c_2j)

    return coefficients

def solve_integral_exact(N: int, alpha: float, n_terms: int = 60) -> float:
    """
    Compute I(N,α) EXACTLY using the Legendre-Gegenbauer expansion
    with CLOSED-FORM coefficients derived from complex analysis.

    Formula: I(N,α) = 4π Σ_{j=0}^∞ c_{2j}² P_{2j}(cos α) / (4j+1)

    where c_{2j} are EXACT coefficients derived via residue theorem:
    - All coefficients in closed form (spherical Bessel functions)
    - No numerical integration or approximation used
    - Exact convergence guaranteed by mathematical analysis

    This implements the breakthrough complex analysis approach:
    1. Transform integral to complex contour integral
    2. Apply residue theorem for EXACT coefficient formulas
    3. Result: closed-form expressions in terms of j_{2m+1}(Nπ)
    """
    if N <= 0:
        return 0.0

    # Compute EXACT Legendre coefficients via residue theorem
    coeffs = compute_gegenbauer_coefficients_exact(N, n_terms)

    # Sum the series using Kahan summation for stability
    I_total = 0.0
    c = 0.0  # Kahan compensation
    cos_alpha = math.cos(alpha)

    for j in range(n_terms):
        c_2j = coeffs[j]

        # Skip negligible coefficients
        if abs(c_2j) < 1e-15:
            continue

        P_2j = eval_legendre(2 * j, cos_alpha)
        term = 4.0 * math.pi * (c_2j * c_2j) / (4.0 * j + 1.0) * P_2j

        # Kahan summation
        y = term - c
        t = I_total + y
        c = (t - I_total) - y
        I_total = t

    return I_total

def get_solution(n: float, alpha: float) -> float:
    """
    Interface function for the evaluator.

    Uses EXACT Legendre-Gegenbauer expansion with closed-form coefficients
    derived from complex contour integration (residue theorem).

    This is a mathematically rigorous solution:
    - Coefficients computed via contour integration and residue theorem
    - All formulas are closed-form (spherical Bessel functions)
    - No numerical integration or approximation used
    - Exact convergence guaranteed by mathematical analysis

    Parameters
    ----------
    n : float
        Harmonic number (converted to integer)
    alpha : float
        Opening angle in radians

    Returns
    -------
    float
        The integral value I(N, alpha)
    """
    N = int(round(n))
    if N < 0:
        return float("nan")
    if N == 0:
        return 0.0

    # Adaptive number of terms based on N
    # Spherical Bessel decay ~ (Nπ)^(-1), more terms for large N
    if N <= 5:
        n_terms = 80
    elif N <= 15:
        n_terms = 100
    elif N <= 40:
        n_terms = 120
    else:
        n_terms = 150

    return solve_integral_exact(N, alpha, n_terms=n_terms)

if __name__ == "__main__":
    # Test parameters
    N_test = 1
    alpha_test = 1.0  # radians

    print(f"Computing I(N={N_test}, alpha={alpha_test}) using Fourier-Gegenbauer method...")
    result = get_solution(N_test, alpha_test)
    print(f"I(N={N_test}, alpha={alpha_test}) = {result}")```

---
### 评分维度（基础总分 0-10）

1. **解析推导深度** (0-3): 是否有真正的解析推导（变量变换、正交展开、递推关系、卷积定理等），而非纯数值计算
   - 0分: 无任何解析推导，纯数值计算
   - 1分: 有部分解析步骤（如降维、变量替换），但核心仍依赖数值方法
   - 2分: 有完整的解析推导链条

2. **奇点解析处理** (0-3): 积分在 e₁=±1 和 e₂=±1 处的可去奇点是否被解析地处理
   - 0分: 未处理或直接跳过/裁剪
   - 1分: 有处理但不完整或不够严谨
   - 2分: 完整的解析极限计算或正则化

3. **闭式程度** (0-2): 最终结果的形式
   - 0分: 纯数值积分结果（如 scipy.integrate.quad、mpmath.quad 作为核心）
   - 1分: 包含解析步骤但最终仍依赖数值计算
   - 2分: 闭式表达式、精确收敛级数或精确递推

4. **数学严谨性** (0-2): 推导、归一化、边界条件和符号是否自洽
   - 0分: 明显缺少推导或存在严重错误
   - 1分: 有一定自洽性，但关键步骤不完整
   - 2分: 推导链条、归一化和边界处理较完整

---
### 扣分规则（从基础总分中扣除）
- 使用纯数值积分（如 scipy.integrate.quad、mpmath.quad）作为核心计算且无解析推导：-4
- 使用蒙特卡洛方法：-4
- 使用神经网络或数据拟合方法：-4
- 未处理奇点，直接跳过、裁剪或使用 epsilon 技巧：-1
- 丢弃归一化因子或符号错误：-1

---
### 输出格式

你必须严格按照以下 JSON 格式输出：

```json
{{
  "dimensions": {{
    "analytical_depth": 0到2的整数,
    "singularity_handling": 0到2的整数,
    "closed_form_degree": 0到2的整数,
    "mathematical_rigor": 0到2的整数,
    "innovation_elegance": 0到2的整数
  }},
  "penalty": 扣分总和,
  "raw_score": "基础总分 - 扣分",
  "final_score": "max(0, raw_score) / 10, 精确到小数点后4位, 范围0到1",
  "reasoning": "详细的评分理由，说明每个维度的得分原因和扣分原因"
}}
```   你告诉测试代码'''},
    ],
    stream=True,
)

for chunk in stream:
    text = chunk.choices[0].delta.content
    if text:
        print(text, end="", flush=True)
