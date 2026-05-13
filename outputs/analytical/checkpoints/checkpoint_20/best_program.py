import math
from scipy.special import gamma
from functools import lru_cache

def compute_d_2k(k: int, N: int) -> float:
    """
    计算泰勒展开系数 d_{2k} - 解析公式
    
    The correct Taylor expansion is:
        1 - (-1)^N cos(Nπx) = Σ_{k=0}^∞ d_{2k} x^{2k}
    
    where d_0 = 1 - (-1)^N and for k ≥ 1:
        d_{2k} = -(-1)^N (-1)^k (Nπ)^{2k} / (2k)!
    """
    if k == 0:
        # d_0 = 1 - (-1)^N
        return 1.0 - ((-1.0) ** N)

    # 闭式表达式: d_{2k} = -(-1)^N (-1)^k (Nπ)^{2k} / (2k)!
    sign = -(((-1.0) ** N) * ((-1.0) ** k))
    A = N * math.pi
    d_2k = sign * (A ** (2 * k)) / math.factorial(2 * k)

    return d_2k

@lru_cache(maxsize=1024)
def compute_J_2k_2j(k: int, j_idx: int, cos_alpha: float) -> float:
    """
    使用解析公式计算 J_{2k,2j} (避免符号求导)
    
    This implements an analytical formula for the mixed derivatives of:
        F(λ,μ) = exp((λ² + μ² + 2λμ cosα)/4)
    
    The analytical result is:
        ∂^(2k)_λ ∂^(2j)_μ F|_(0,0) = Σ_{r=0}^{min(k,j)} C(k,j,r) (cosα)^(2r)
    
    where:
        C(k,j,r) = (2k)! (2j)! / [(k-r)! (j-r)! r!² 2^{k+j-r}]
    
    Finally:
        J_{2k,2j} = 2π^{3/2} / Γ(k+j+3/2) × Σ_{r=0}^{min(k,j)} C(k,j,r) (cosα)^(2r)
    """
    if k == 0 and j_idx == 0:
        # Special case: J_{0,0} = 2π^{3/2} / Γ(3/2) = 2π^{3/2} / (√π/2) = 4π
        return 4.0 * math.pi

    # Compute the sum over r: Σ_{r=0}^{min(k,j)} C(k,j,r) (cosα)^(2r)
    min_r = min(k, j_idx)
    sum_coeff = 0.0

    # Pre-compute factorials for efficiency
    fact_2k = math.factorial(2 * k)
    fact_2j = math.factorial(2 * j_idx)

    for r in range(min_r + 1):
        # C(k,j,r) = (2k)! (2j)! / [(k-r)! (j-r)! r!² 2^{k+j-r}]
        numerator = fact_2k * fact_2j
        denominator = (
            math.factorial(k - r) *
            math.factorial(j_idx - r) *
            (math.factorial(r) ** 2) *
            (2.0 ** (k + j_idx - r))
        )
        coeff = numerator / denominator
        sum_coeff += coeff * (cos_alpha ** (2 * r))

    # J_{2k,2j} = 2π^{3/2} / Γ(k+j+3/2) × sum_coeff
    gamma_val = gamma(k + j_idx + 1.5)
    J_val = 2.0 * (math.pi ** 1.5) * sum_coeff / gamma_val

    return J_val

def solve_integral_method2(N: int, alpha: float, max_k: int = 25) -> float:
    """
    计算总积分 I(N, alpha) - 改进版
    
    :param N: 整数参数
    :param alpha: 弧度参数
    :param max_k: 泰勒级数和矩阵元计算的截断阶数
    """
    if N <= 0:
        return 0.0

    I_total = 0.0
    cos_alpha = math.cos(alpha)

    # Kahan summation for numerical stability
    c = 0.0  # Running compensation for Kahan summation

    # I(N, \alpha) = \sum_{k=0}^{\infty} \sum_{j=0}^{\infty} d_{2k} d_{2j} J_{2k,2j}(\alpha)
    for k in range(max_k + 1):
        d_2k = compute_d_2k(k, N)

        # Skip negligible coefficients - adaptive threshold
        if abs(d_2k) < 1e-20:
            continue

        for j in range(max_k + 1):
            d_2j = compute_d_2k(j, N)

            # Skip negligible coefficients - adaptive threshold
            if abs(d_2j) < 1e-20:
                continue

            J_val = compute_J_2k_2j(k, j, cos_alpha)

            # Kahan summation: I_total += d_2k * d_2j * J_val
            y = d_2k * d_2j * J_val - c
            t = I_total + y
            c = (t - I_total) - y
            I_total = t

    return I_total

def get_solution(n: float, alpha: float) -> float:
    """
    evaluator调用的接口函数

    Parameters
    ----------
    n : float
        Harmonic number (会被转换为整数)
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

    # Adaptive truncation: increase max_k for better convergence
    # The series converges factorially, but we need enough terms for accuracy
    if N <= 5:
        max_k = 20
    elif N <= 15:
        max_k = 25
    elif N <= 40:
        max_k = 30
    else:
        max_k = 35

    return solve_integral_method2(N, alpha, max_k=max_k)

if __name__ == "__main__":
    # 测试参数 (N 保持在较小数值，以防单项式方法发生灾难性相消)
    N_test = 1
    alpha_test = 1.0  # 弧度
    truncation_limit = 6  # 限制截断项数，求高阶符号导数较耗时
    
    print(f"正在使用 Method 2 估算 I(N={N_test}, alpha={alpha_test})...")
    result = solve_integral_method2(N_test, alpha_test, max_k=truncation_limit)
    print(f"I(N={N_test}, alpha={alpha_test}) 的计算结果约为: {result}")