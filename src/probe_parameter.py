"""Stage B: try a shared quartic V and a rational affine energy cap on each cell."""
import argparse
from functools import lru_cache
import json
import math

import cvxpy as cp
import numpy as np
import sympy as sp

from probe_mhd import X, equilibria, model, sos_identity


JACOBIAN = sp.lambdify(X, sp.Matrix(model(0)).jacobian(X), "numpy")


@lru_cache(maxsize=None)
def branch(theta):
    state, _, residual = equilibria(model(theta))
    singular_value = np.linalg.svd(JACOBIAN(*state), compute_uv=False)[-1]
    return (state[3:] @ state[3:]) / 2, residual, float(singular_value)


def cell(left, right, floor, solver):
    # All bounds internal to this solve use scaled magnetic energy; the
    # numerator and denominator of the reported relative gap use physical units.
    shared = None
    margin = cp.Variable()
    constraints, identities, grams, caps, bounds = [], [], [], [], []
    for t in (left, right):
        lower, _, _ = branch(t)
        cap = sp.Rational(math.ceil(100000 * 1.0003 * lower), 100000)
        caps.append(cap)
        shared, blocks, bound, identity = sos_identity(model(t), t, 4, False, shared)
        bounds.append(bound)
        constraints.extend([bound == float(cap), identity == 0])
        constraints.extend(q >> margin*np.eye(q.shape[0]) for q in blocks)
        identities.append(identity)
        grams.extend(blocks)
    objective = cp.Maximize(margin)
    if floor is not None:
        constraints.append(margin == floor)
        objective = cp.Minimize(sum(cp.trace(q) for q in grams))
    problem = cp.Problem(objective, constraints)
    opts = (dict(max_threads=1, tol_feas=1e-9, tol_gap_abs=1e-9, tol_gap_rel=1e-9)
            if solver == "CLARABEL" else dict(eps=1e-8, max_iters=30000))
    problem.solve(solver=solver, **opts)
    if any(q.value is None for q in grams):
        return dict(left=str(left), right=str(right), solver=solver, status=problem.status, floor=floor)
    gaps, residuals, singular_values = [], [], []
    for i in range(5):
        s = sp.Rational(i, 4)
        t = (1-s)*left + s*right
        cap = float((1-s)*caps[0] + s*caps[1]) * 1377/128
        lower, res, singular_value = branch(t)
        gaps.append((cap-lower*1377/128)/max(1, abs(cap)))
        residuals.append(res)
        singular_values.append(singular_value)
    return dict(left=str(left), right=str(right), caps_scaled=list(map(str, caps)),
                status=problem.status, solver=solver, floor=floor,
                min_eig=min(float(np.linalg.eigvalsh(q.value)[0]) for q in grams),
                cap_res=max(abs(float(b.value)-float(c)) for b,c in zip(bounds,caps)),
                coef_res=max(float(np.linalg.norm(item.value, np.inf)) for item in identities),
                min_gap=min(gaps), max_gap=max(gaps), root_res=max(residuals),
                min_root_sigma=min(singular_values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="3")
    parser.add_argument("--end", default="6")
    parser.add_argument("--step", default="1/4")
    parser.add_argument("--floor", type=float, help="fixed trial Gram margin, e.g. 1e-7")
    parser.add_argument("--solver", choices=["CLARABEL", "SCS"], default="CLARABEL")
    args = parser.parse_args()
    lo, hi, step = map(sp.Rational, (args.start, args.end, args.step))
    if not (0 < lo < hi and step > 0 and ((hi-lo)/step).is_Integer):
        parser.error("Expected positive bounds and an integer number of cells")
    for i in range(int((hi-lo)/step)):
        print(json.dumps(cell(lo + i*step, lo + (i+1)*step, args.floor, args.solver)), flush=True)
