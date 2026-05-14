import math
import sympy as sp
from scipy.special import gamma

def compute_d_2k(k: int, N: int) -> float:
    """
    计算泰勒展开系数 d_{2k} (参考论文 Equation 7)
    """
    A = N * math.pi
    term_sum = 0.0
    
    # \sum_{j=1}^{k} \frac{(-1)^j A^{2j}}{(2j)!}
    for j in range(1, k + 1):
        term_sum += ((-1)**j * A**(2*j)) / math.factorial(2*j)
        
    d_2k = -((-1)**N) * term_sum + (1 - (-1)**N)
    return d_2k

def compute_J_2k_2j(k: int, j_idx: int, alpha_val: float) -> float:
    """
    使用 Method 2 (Gaussian Integral Lifting) 计算 J_{2k, 2j}
    参考论文 Equations 14-18
    """
    # 定义符号变量
    lmbda, mu = sp.symbols('lambda mu')
    
    # 定义指数部分：(\lambda^2 + \mu^2 + 2\lambda\mu \cos \alpha) / 4
    exponent = (lmbda**2 + mu**2 + 2 * lmbda * mu * math.cos(alpha_val)) / 4
    expr = sp.exp(exponent)
    
    # 计算偏导数: \partial_{\lambda}^{2k} \partial_{\mu}^{2j}
    if k > 0:
        expr = sp.diff(expr, (lmbda, 2*k))
    if j_idx > 0:
        expr = sp.diff(expr, (mu, 2*j_idx))
        
    # 代入 \lambda = 0, \mu = 0
    derivative_val = float(expr.subs({lmbda: 0, mu: 0}))
    
    # M = \pi^{3/2} * derivative_val
    M = (math.pi ** 1.5) * derivative_val
    
    # 反解 J_{2k, 2j}: J_{2k, 2j} = 2M / \Gamma(k + j + 3/2)
    gamma_val = gamma(k + j_idx + 1.5)
    J_val = 2 * M / gamma_val
    
    return J_val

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