import math
from scipy.special import eval_legendre
from scipy.integrate import quad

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

def compute_gegenbauer_coefficients(N: int, n_terms: int) -> list:
    """
    Compute Gegenbauer expansion coefficients a_n for f_N(x) using numerical integration.
    
    The expansion is: f_N(x) = Σ a_n C^(3/2)_{2n}(x)
    where C^(3/2)_m are Gegenbauer polynomials.
    
    Using orthogonality: ∫_{-1}^1 f_N(x) P_{2n}(x) dx = a_n * h_n
    with h_n = 2/(4n+1) (normalized Legendre polynomials)
    """
    coefficients = []
    
    for n in range(n_terms):
        # Compute a_n = (2n + 1/2) * ∫_{-1}^1 f_N(x) P_{2n}(x) dx
        # Using high-precision numerical integration
        
        def integrand(x):
            return f_N(N, x) * eval_legendre(2 * n, x)
        
        # Use adaptive quadrature for better accuracy
        result, _ = quad(integrand, -1.0, 1.0, epsabs=1e-10, epsrel=1e-10, limit=100)
        
        # Normalize coefficient
        a_n = (2 * n + 0.5) * result
        coefficients.append(a_n)
    
    return coefficients

def solve_integral_gegenbauer(N: int, alpha: float, n_terms: int = 60) -> float:
    """
    Compute I(N,α) using Fourier-Gegenbauer convolution method.
    
    Formula: I(N,α) = 4π Σ_{n=0}^∞ a_n²/(4n+1) P_{2n}(cos α)
    where a_n are Gegenbauer expansion coefficients of f_N(x).
    """
    if N <= 0:
        return 0.0
    
    # Compute Gegenbauer coefficients
    coeffs = compute_gegenbauer_coefficients(N, n_terms)
    
    # Sum the series using Kahan summation for stability
    I_total = 0.0
    c = 0.0  # Kahan compensation
    cos_alpha = math.cos(alpha)
    
    for n in range(n_terms):
        a_n = coeffs[n]
        
        # Skip negligible coefficients
        if abs(a_n) < 1e-15:
            continue
        
        P_2n = eval_legendre(2 * n, cos_alpha)
        term = 4.0 * math.pi * (a_n * a_n) / (4.0 * n + 1.0) * P_2n
        
        # Kahan summation
        y = term - c
        t = I_total + y
        c = (t - I_total) - y
        I_total = t
    
    return I_total

def get_solution(n: float, alpha: float) -> float:
    """
    Interface function for the evaluator.

    Uses Fourier-Gegenbauer convolution method with spherical convolution theorem.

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
    # Higher N requires more terms for accurate representation
    if N <= 5:
        n_terms = 50
    elif N <= 15:
        n_terms = 60
    elif N <= 40:
        n_terms = 70
    else:
        n_terms = 80

    return solve_integral_gegenbauer(N, alpha, n_terms=n_terms)

if __name__ == "__main__":
    # Test parameters
    N_test = 1
    alpha_test = 1.0  # radians

    print(f"Computing I(N={N_test}, alpha={alpha_test}) using Fourier-Gegenbauer method...")
    result = get_solution(N_test, alpha_test)
    print(f"I(N={N_test}, alpha={alpha_test}) = {result}")