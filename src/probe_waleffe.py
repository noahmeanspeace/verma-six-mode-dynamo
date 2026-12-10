"""Stage B floating-point screen for Waleffe's four-amplitude shear-flow model.

With X=(M,U,V,W), d_i=r_i/R, s_i ordered as (mean, streak, roll, wave),
the ODE in physical time is
    M' = d1*(1-M) - s2*U*V + s1*W**2
    U' = -d2*U + s2*M*V - s4*W**2
    V' = -d3*V + s3*W**2
    W' = (-d4 - s1*M + s4*U - s3*V)*W.
References: Waleffe (1997), eq. (20), https://doi.org/10.1063/1.869185
and Lebovitz, sec. 3, https://people.cs.uchicago.edu/~lebovitz/metal.pdf
(translate his x1 by M=1+x1). Use the decimal coefficients printed there.
Phi=1-M measures input deficit relative to laminar input. Its long-time
mean equals that of 1-D/d1, D=sum(d_i*X_i**2), by the energy balance.
Usage: python -B src/probe_waleffe.py [R ...]   (default 190).
"""

import argparse
from collections import defaultdict
from itertools import combinations_with_replacement

import cvxpy as cp
import numpy as np
from numpy.polynomial import Polynomial
import sympy as sp


RATES = (2.4649, 5.1984, 7.6729, 7.1289)
COUPLINGS = (0.31, 1.29, 0.22, 0.68)
STATE = sp.symbols("M U V W")


def field(state, damping):
    m, u, v, w = state
    d1, d2, d3, d4 = damping
    s1, s2, s3, s4 = COUPLINGS
    return (
        d1 * (1 - m) - s2 * u * v + s1 * w**2,
        -d2 * u + s2 * m * v - s4 * w**2,
        -d3 * v + s3 * w**2,
        (-d4 - s1 * m + s4 * u - s3 * v) * w,
    )


def equilibria(damping):
    """Eliminate W^2, then M,U in terms of V; keep one of each +/-W pair."""
    d1, d2, d3, d4 = damping
    s1, s2, s3, s4 = COUPLINGS
    v = Polynomial([0, 1])
    wave_squared = (d3 / s3) * v
    det = d1 * d2 + (s2 * v) ** 2
    m_num = d2 * (d1 + s1 * wave_squared) + s2 * v * s4 * wave_squared
    u_num = s2 * v * (d1 + s1 * wave_squared) - d1 * s4 * wave_squared
    cubic = (d4 + s3 * v) * det + s1 * m_num - s4 * u_num
    yield np.array([1.0, 0.0, 0.0, 0.0])
    for root in cubic.roots():
        if abs(root.imag) < 1e-10 and root.real > 0:
            roll = root.real
            yield np.array([m_num(roll) / det(roll), u_num(roll) / det(roll),
                            roll, np.sqrt(wave_squared(roll))])


def monomials(degree):
    for order in range(degree + 1):
        for indices in combinations_with_replacement(range(4), order):
            yield tuple(indices.count(i) for i in range(4))


def solve_sos(damping, degree, localized=False):
    # B = Phi + grad(A).f + z_even' Q_even z_even + z_odd' Q_odd z_odd.
    # W-reflection preserves f and Phi. Averaging A and the Gram polynomial
    # over the two signs loses no bound. Exclude the irrelevant constant in A.
    bound = cp.Variable()
    coeff = defaultdict(float)
    coeff[(0, 0, 0, 0)] = 1 - bound
    coeff[(1, 0, 0, 0)] = -1
    poly_field = [sp.Poly(fi, *STATE).terms() for fi in field(STATE, damping)]
    basis = [m for m in monomials(degree) if sum(m) and m[3] % 2 == 0]
    auxiliary = cp.Variable(len(basis))
    for index, exponent in enumerate(basis):
        for axis, power in enumerate(exponent):
            if not power:
                continue
            derivative = list(exponent)
            derivative[axis] -= 1
            for term, factor in poly_field[axis]:
                key = tuple(x + y for x, y in zip(derivative, term))
                coeff[key] += power * float(factor) * auxiliary[index]

    # For these published r_i, d1=min(d_i). Outside the unit ball,
    # (|X|)' <= d1*(1-|X|); also V(t) >= exp(-d3*t)*V(0).
    # Thus every omega-limit set is in {|X|<=1, V>=0}, even for initial
    # data that never enter that closed set at finite time.
    weights = [sp.Poly(1, *STATE)]
    if localized:
        weights.extend(sp.Poly(g, *STATE) for g in (1 - sum(x*x for x in STATE), STATE[2]))

    grams = []
    for weight in weights:
        max_order = (degree - weight.total_degree()) // 2
        for parity in (0, 1):
            block = [m for m in monomials(max_order) if m[3] % 2 == parity]
            if not block:
                continue
            gram = cp.Variable((len(block), len(block)), symmetric=True)
            grams.append(gram)
            for i, left in enumerate(block):
                for j in range(i, len(block)):
                    pair = tuple(x + y for x, y in zip(left, block[j]))
                    for shift, factor in weight.terms():
                        key = tuple(x + y for x, y in zip(pair, shift))
                        coeff[key] += float(factor) * (1 if i == j else 2) * gram[i, j]

    # This also imposes cancellation of all degree-(degree+1) terms.
    residual = cp.hstack(list(coeff.values()))
    problem = cp.Problem(cp.Minimize(bound), [residual == 0, *(g >> 0 for g in grams)])
    problem.solve(solver=cp.CLARABEL, max_iter=400, tol_gap_abs=1e-9,
                  tol_gap_rel=1e-9, tol_feas=1e-9)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"degree {degree}: {problem.status}")
    min_eig = min(np.linalg.eigvalsh(g.value)[0] for g in grams)
    return problem.status, bound.value, max(abs(residual.value)), min_eig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reynolds", nargs="*", type=float, default=[190])
    args = parser.parse_args()
    for reynolds in args.reynolds:
        if not np.isfinite(reynolds) or reynolds <= 0:
            parser.error("R must be finite and positive")
        damping = np.array(RATES) / reynolds
        print(f"R={reynolds:g}, Phi=1-M (floating point)")
        values = []
        for state in equilibria(damping):
            values.append(1 - state[0])
            print(f"  X={np.array2string(state, precision=10)} Phi={values[-1]:.10f}"
                  f" |f|inf={max(abs(np.asarray(field(state, damping)))):.2e}")
        for degree, localized in ((2, False), (4, False), (4, True)):
            status, bound, residual, min_eig = solve_sos(damping, degree, localized)
            gap = (bound - max(values)) / max(1.0, abs(bound))
            scope = "ball+roll" if localized else "global"
            print(f"  deg={degree} {scope} {status} B={bound:.10f} gap={gap:.3e}"
                  f" coeff_res={residual:.2e} Gram_min={min_eig:.2e}")


if __name__ == "__main__":
    main()
