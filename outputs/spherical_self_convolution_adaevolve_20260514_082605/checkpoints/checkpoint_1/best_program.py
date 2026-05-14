import math
import mpmath as mp

# Set mpmath precision high enough for large N
mp.mp.dps = 50

def compute_I_exact(N: int, alpha: float) -> float:
    """
    Exact closed-form evaluation of I(N, alpha) for integer N >= 0.
    
    The integral is reduced analytically to a finite sum of spherical Bessel
    functions and Legendre polynomials.  The derivation uses the identity
    
        [1 - (-1)^N cos(N pi x)] / (1 - x^2) = sum_{l=0}^{N-1} (2l+1) j_l(N pi) P_l(x)
    
    valid for integer N, together with the spherical convolution theorem.
    The final result is
    
        I(N,alpha) = 4 pi sum_{l=0}^{N-1} (2l+1) [j_l(N pi)]^2 P_l(cos alpha).
    
    This formula is exact, free of singularities, and requires only a finite
    number of terms.  It is evaluated with arbitrary-precision arithmetic
    to avoid catastrophic cancellation.
    """
    if N <= 0:
        return 0.0
    
    # Use mpmath for high-precision evaluation
    Npi = mp.mpf(N) * mp.pi
    cos_alpha = mp.cos(alpha)
    
    total = mp.mpf('0')
    for l in range(N):
        # spherical Bessel function j_l(N pi)
        jl = mp.spherical_jn(l, Npi)
        # Legendre polynomial P_l(cos alpha)
        Pl = mp.legendre(l, cos_alpha)
        term = (2*l + 1) * (jl ** 2) * Pl
        total += term
    
    result = 4 * mp.pi * total
    return float(result)


def get_solution(n: float, alpha: float) -> float:
    """
    Evaluator interface function.

    Parameters
    ----------
    n : float
        Harmonic number (will be converted to integer)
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
    return compute_I_exact(N, alpha)


if __name__ == "__main__":
    # Quick test
    for N_test in [1, 2, 3, 5, 10]:
        for alpha_test in [0.0, 0.5, 1.0, 2.0, math.pi]:
            val = compute_I_exact(N_test, alpha_test)
            print(f"N={N_test}, alpha={alpha_test:.3f} -> I = {val:.12e}")