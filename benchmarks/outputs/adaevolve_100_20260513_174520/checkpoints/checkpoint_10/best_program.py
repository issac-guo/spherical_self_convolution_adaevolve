import math
from functools import lru_cache

import mpmath as mp

@lru_cache(maxsize=None)
def compute_d_2k(k: int, N: int) -> mp.mpf:
    """Exact even Taylor coefficient d_{2k}."""
    A = mp.mpf(N) * mp.pi
    parity = -1 if (N % 2) else 1
    if k <= 0:
        return mp.mpf(1 - parity)
    term_sum = mp.mpf("0")
    term = mp.mpf("1")
    for j in range(1, k + 1):
        term *= -(A * A) / ((2 * j - 1) * (2 * j))
        term_sum += term
    return -(parity * term_sum) + (1 - parity)

@lru_cache(maxsize=None)
def compute_J_2k_2j(k: int, j_idx: int, alpha_val: float) -> mp.mpf:
    """Exact kernel via closed-form coefficient extraction."""
    c = mp.cos(alpha_val)
    total = mp.mpf("0")
    for m in range(0, min(k, j_idx) + 1):
        a = k - m
        b = j_idx - m
        total += (
            (c ** m)
            / (mp.factorial(m) * mp.factorial(a) * mp.factorial(b) * (4 ** (k + j_idx - m)))
        )
    deriv = mp.factorial(2 * k) * mp.factorial(2 * j_idx) * total
    return 2 * (mp.pi ** mp.mpf("1.5")) * deriv / mp.gamma(k + j_idx + mp.mpf("1.5"))

def solve_integral_method2(N: int, alpha: float, max_k: int = 5) -> float:
    """
    通过 Method 2 计算总积分 I(N, alpha)
    :param N: 整数参数
    :param alpha: 弧度参数
    :param max_k: 泰勒级数和矩阵元计算的截断阶数
    """
    if N <= 0:
        return 0.0
        
    I_total = 0.0
    
    # I(N, \alpha) = \sum_{k=0}^{\infty} \sum_{j=0}^{\infty} d_{2k} d_{2j} J_{2k,2j}(\alpha)
    for k in range(max_k):
        for j in range(max_k):
            d_2k = compute_d_2k(k, N)
            d_2j = compute_d_2k(j, N)
            
            # 优化：如果系数为 0，则跳过耗时的求导计算
            if d_2k == 0 or d_2j == 0:
                continue
                
            J_val = compute_J_2k_2j(k, j, alpha)
            
            I_total += d_2k * d_2j * J_val
            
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

    # 使用合理的截断阶数进行计算
    # 对于较大的N，增加max_k以保持精度
    max_k = max(5, min(10, N // 5))

    return solve_integral_method2(N, alpha, max_k=max_k)

if __name__ == "__main__":
    # 测试参数 (N 保持在较小数值，以防单项式方法发生灾难性相消)
    N_test = 1
    alpha_test = 1.0  # 弧度
    truncation_limit = 6  # 限制截断项数，求高阶符号导数较耗时
    
    print(f"正在使用 Method 2 估算 I(N={N_test}, alpha={alpha_test})...")
    result = solve_integral_method2(N_test, alpha_test, max_k=truncation_limit)
    print(f"I(N={N_test}, alpha={alpha_test}) 的计算结果约为: {result}")