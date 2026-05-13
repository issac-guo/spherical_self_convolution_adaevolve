#!/usr/bin/env python3
r"""
Reproducible implementation of Method 6 from
"Solving an Open Problem in Theoretical Physics using AI-Assisted Discovery".

This file follows the paper's Section 6.1 ("The Gegenbauer Method"):

1. Expand f_N(t) in the Gegenbauer basis C_{2m}^{(3/2)}(t).
2. Use the closed-form coefficient formula
   b_{2m} = -A (-1)^(N+m) j_{2m+1}(A) (4m+3) / ((2m+1)(2m+2)),
   where A = N * pi and j_l is the spherical Bessel function.
3. Recover the Legendre coefficients through the tail identity
   C_{2j} = (4j+1) * sum_{m=j}^\infty b_{2m}.
4. Use C_0 = Cin(2A) / 2 to anchor the tail sums exactly.
5. Evaluate
   I(N, alpha) = 4*pi * sum_{j=0}^\infty C_{2j}^2 P_{2j}(cos(alpha)) / (4j+1).

The series is truncated adaptively in high precision. This is intended as a
clear, faithful reproduction script rather than a highly optimized evaluator.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Optional

import mpmath as mp


LOG10_E = 0.4342944819032518
TARGET_DIGITS = 30
SAFETY_DIGITS = 40
MIN_WORKING_DPS = 80
CONSECUTIVE_SMALL_TERMS = 8


@dataclass
class Method6Result:
    value: mp.mpf
    working_dps: int
    terms_used: int
    converged: bool


def _required_dps(n_int: int) -> int:
    """Precision heuristic matching the paper's large-cancellation regime."""
    a_est = n_int * math.pi
    estimated_loss = a_est * LOG10_E
    return max(MIN_WORKING_DPS, int(math.ceil(estimated_loss + TARGET_DIGITS + SAFETY_DIGITS)))


def _cin(z: mp.mpf) -> mp.mpf:
    """Generalized cosine integral Cin(z) = gamma + log(z) - Ci(z)."""
    return mp.euler + mp.log(z) - mp.ci(z)


def _spherical_bessel_j(order: int, x: mp.mpf) -> mp.mpf:
    """Evaluate the spherical Bessel function j_order(x)."""
    if x == 0:
        return mp.mpf(1) if order == 0 else mp.mpf(0)
    nu = order + mp.mpf("0.5")
    return mp.sqrt(mp.pi / (2 * x)) * mp.besselj(nu, x)


def _gegenbauer_b_even(m: int, n_int: int, a: mp.mpf) -> mp.mpf:
    """Paper Eq. (42): coefficient b_{2m}."""
    sign = -1 if (n_int + m) % 2 else 1
    numerator = -(a * sign) * _spherical_bessel_j(2 * m + 1, a) * (4 * m + 3)
    denominator = (2 * m + 1) * (2 * m + 2)
    return numerator / denominator


def _next_legendre(prev_prev: mp.mpf, prev: mp.mpf, degree: int, x: mp.mpf) -> mp.mpf:
    """Three-term recurrence for P_degree(x)."""
    return ((2 * degree - 1) * x * prev - (degree - 1) * prev_prev) / degree


def evaluate_method6(
    n: float,
    alpha: float,
    *,
    working_dps: Optional[int] = None,
    hard_cap: Optional[int] = None,
    rel_tol: str = "1e-28",
    abs_tol: str = "1e-40",
) -> Method6Result:
    """
    Evaluate I(N, alpha) using the Method 6 Gegenbauer construction.

    Returns high-precision diagnostics instead of only a float so callers can
    see whether the adaptive truncation converged.
    """
    n_rounded = int(round(n))
    if not math.isclose(n, n_rounded):
        return Method6Result(value=mp.nan, working_dps=0, terms_used=0, converged=False)

    n_int = abs(n_rounded)
    if n_int == 0:
        return Method6Result(value=mp.mpf(0), working_dps=working_dps or MIN_WORKING_DPS, terms_used=0, converged=True)

    dps = working_dps or _required_dps(n_int)
    rel_tol_mpf = mp.mpf(rel_tol)
    abs_tol_mpf = mp.mpf(abs_tol)

    with mp.workdps(dps):
        a = mp.mpf(n_int) * mp.pi
        x = mp.cos(mp.mpf(alpha))
        c0 = _cin(2 * a) / 2

        if hard_cap is None:
            a_float = float(n_int * math.pi)
            hard_cap = int(math.ceil(a_float + 12.0 * math.sqrt(a_float + 1.0) + 50.0))

        prefix_b = mp.mpf(0)
        spectral_sum = c0 * c0
        max_scale = max(mp.mpf(1), abs(spectral_sum))
        small_count = 0
        converged = False

        p_l_minus_two = mp.mpf(1)  # P_0(x)
        p_l_minus_one = x          # P_1(x)
        current_degree = 0
        current_even_legendre = mp.mpf(1)

        for j in range(1, hard_cap + 1):
            prefix_b += _gegenbauer_b_even(j - 1, n_int, a)
            tail_sum = c0 - prefix_b
            c_2j = (4 * j + 1) * tail_sum

            while current_degree < 2 * j:
                next_degree = current_degree + 1
                if next_degree == 1:
                    current_value = p_l_minus_one
                else:
                    current_value = _next_legendre(p_l_minus_two, p_l_minus_one, next_degree, x)
                    p_l_minus_two, p_l_minus_one = p_l_minus_one, current_value
                current_degree = next_degree
                if current_degree == 1:
                    p_l_minus_two = mp.mpf(1)
                    p_l_minus_one = current_value
            current_even_legendre = p_l_minus_one if current_degree > 0 else mp.mpf(1)

            contribution = (c_2j * c_2j * current_even_legendre) / (4 * j + 1)
            spectral_sum += contribution

            max_scale = max(max_scale, abs(spectral_sum), abs(contribution), abs(c_2j))
            tail_small = abs(tail_sum) <= max(abs_tol_mpf, rel_tol_mpf * max_scale)
            contrib_small = abs(contribution) <= max(abs_tol_mpf, rel_tol_mpf * max_scale)

            if j > max(12, n_int // 2) and tail_small and contrib_small:
                small_count += 1
            else:
                small_count = 0

            if small_count >= CONSECUTIVE_SMALL_TERMS:
                converged = True
                terms_used = j
                break
        else:
            terms_used = hard_cap

        value = 4 * mp.pi * spectral_sum
        return Method6Result(value=value, working_dps=dps, terms_used=terms_used, converged=converged)


def get_solution(n: float, alpha: float) -> float:
    """
    Framework wrapper used by AdaEvolve evaluators.

    Returns NaN if the adaptive truncation did not converge under the current
    heuristic cap.
    """
    result = evaluate_method6(n, alpha)
    if not result.converged:
        return float("nan")
    return float(result.value)


def _print_sample_curve() -> None:
    """Print a small table close to the paper's Figure 1 settings."""
    sample_ns = [1, 2, 3, 5, 8, 10, 15]
    sample_alphas = [k * math.pi / 8 for k in range(9)]

    print("N,alpha,value,terms_used,working_dps,converged")
    for n_value in sample_ns:
        for alpha_value in sample_alphas:
            result = evaluate_method6(float(n_value), alpha_value)
            print(
                f"{n_value},"
                f"{alpha_value:.12f},"
                f"{mp.nstr(result.value, 18)},"
                f"{result.terms_used},"
                f"{result.working_dps},"
                f"{result.converged}"
            )


def _run_self_test() -> None:
    """A few symmetry-oriented smoke tests."""
    test_cases = [
        (1, 0.0),
        (1, math.pi / 2),
        (5, 0.7),
        (10, 1.0),
        (15, 0.2),
    ]

    print("Method 6 self-test")
    print("-" * 72)
    for n_value, alpha_value in test_cases:
        left = evaluate_method6(float(n_value), alpha_value)
        right = evaluate_method6(float(n_value), math.pi - alpha_value)
        symmetry_gap = abs(left.value - right.value)
        print(
            f"N={n_value:2d} alpha={alpha_value: .6f} "
            f"value={mp.nstr(left.value, 18):>22} "
            f"symmetry_gap={mp.nstr(symmetry_gap, 5):>10} "
            f"terms={left.terms_used:4d} dps={left.working_dps:4d} "
            f"ok={left.converged and right.converged}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the paper's Method 6 (Gegenbauer method).")
    parser.add_argument("--n", type=float, help="Integer N parameter.")
    parser.add_argument("--alpha", type=float, help="Angle alpha in radians.")
    parser.add_argument("--dps", type=int, help="Override working precision.")
    parser.add_argument("--max-terms", type=int, help="Override the adaptive hard cap.")
    parser.add_argument("--curve", action="store_true", help="Print a CSV table for the Figure 1 style scan.")
    args = parser.parse_args()

    if args.curve:
        _print_sample_curve()
        return

    if args.n is not None and args.alpha is not None:
        result = evaluate_method6(args.n, args.alpha, working_dps=args.dps, hard_cap=args.max_terms)
        print(f"value       = {mp.nstr(result.value, 25)}")
        print(f"terms_used  = {result.terms_used}")
        print(f"working_dps = {result.working_dps}")
        print(f"converged   = {result.converged}")
        return

    _run_self_test()


if __name__ == "__main__":
    main()
