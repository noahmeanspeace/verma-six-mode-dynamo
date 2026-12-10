"""Stage B only. Print numerical equilibrium and SOS diagnostics as JSON lines."""
import argparse
from collections import defaultdict
from itertools import combinations_with_replacement
import json

import cvxpy as cp
import numpy as np
from scipy import sparse
from scipy.optimize import root
import sympy as sp


def monomials(n, degree):
    for power in range(degree + 1):
        for indices in combinations_with_replacement(range(n), power):
            yield tuple(indices.count(j) for j in range(n))


X = sp.symbols("x1 x2 x3 y1 y2 y3")
ZERO = (0,) * 6


def model(theta):
    # x = r(h) u, y = r(h) b; scaled forcing (theta, 2*theta, 0).
    # h=1/2, Pm=2. t and all linear rates are unchanged.
    x, y, z, a, b, c = X
    return [
        3*(y*z-b*c)/4 - 2*x + theta,
        7*(x*z-a*c)/4 - 2*y + 2*theta,
        -5*(x*y-a*b)/2 - 6*z,
        5*(y*c-b*z)/4 - a,
        5*(x*c-a*z)/4 - b,
        (a*y-x*b)/2 - 3*c,
    ]


def equilibria(field):
    rhs = sp.lambdify(X, field, "numpy")
    jac = sp.lambdify(X, sp.Matrix(field).jacobian(X), "numpy")
    rng = np.random.default_rng(1608)
    roots = []
    for start in [np.zeros(6), *rng.normal(size=(96, 6))*2.5]:
        sol = root(lambda x: rhs(*x), start, jac=lambda x: jac(*x), tol=1e-11)
        state = sol.x
        if not sol.success or np.linalg.norm(rhs(*state), np.inf) > 1e-9:
            continue
        if all(np.linalg.norm(state - other) > 1e-6 for other in roots):
            roots.append(state)
    if not roots:
        raise RuntimeError("No equilibrium candidates")
    state = max(roots, key=lambda x: np.dot(x[3:], x[3:]))
    return state, len(roots), float(np.linalg.norm(rhs(*state), np.inf))


def sparse_map(entries, rows, cols):
    if not entries:
        return sparse.csc_matrix((rows, cols))
    i, j, v = zip(*entries)
    return sparse.coo_matrix((v, (i, j)), shape=(rows, cols)).tocsc()


def sos_identity(field, theta, degree, localized, coeffs=None):
    # Identities include degree degree+1, even though Gram RHS ends at degree.
    # This enforces cancellation of every top odd-degree monomial.
    powers = [p for p in monomials(6, degree + 1) if sum(p[3:]) % 2 == 0]
    row = {p: i for i, p in enumerate(powers)}
    size = len(powers)
    potential = [p for p in powers if 0 < sum(p) <= degree]
    terms = [sp.Poly(f, *X).terms() for f in field]
    entries = []
    for col, p in enumerate(potential):
        for k, power in enumerate(p):
            if power:
                for q, coeff in terms[k]:
                    target = tuple(i+j-int(l == k) for l, (i,j) in enumerate(zip(p,q)))
                    entries.append((row[target], col, float(power * coeff)))
    lie = sparse_map(entries, size, len(potential))
    phi = np.zeros(size)
    for k in range(3, 6):
        phi[row[tuple(2*int(i == k) for i in range(6))]] = 0.5
    unit = np.zeros(size)
    unit[row[ZERO]] = 1
    if coeffs is None:
        coeffs = cp.Variable(len(potential))
    # Ball ||(x,y)||^2 <= 5 theta^2 + 1. For scaling use g=1-||.||^2/R^2.
    radius_squared = 5*float(theta)**2 + 1
    ball = [(ZERO, 1.0)]
    ball.extend((tuple(2*int(i == k) for i in range(6)), -1/radius_squared)
                for k in range(6))
    bases = [(degree // 2, [(ZERO, 1.0)])]
    if localized:
        bases.append((degree // 2 - 1, ball))
    gram_coeffs = cp.Constant(np.zeros(size))
    grams = []
    for basis_degree, factor in bases:
        blocks = defaultdict(list)
        for p in monomials(6, basis_degree):
            blocks[sum(p[3:]) % 2].append(p)
        for block in blocks.values():
            n = len(block)
            gram = cp.Variable((n,n), symmetric=True)
            grams.append(gram)
            entries = []
            for i, p in enumerate(block):
                for j, q in enumerate(block):
                    for shift, weight in factor:
                        target = tuple(a+b+c for a,b,c in zip(p,q,shift))
                        entries.append((row[target], i+n*j, weight))
            mapping = sparse_map(entries, size, n*n)
            gram_coeffs += mapping @ cp.vec(gram, order="F")
    bound = cp.Variable()
    identity = bound*unit - phi - lie @ coeffs - gram_coeffs
    return coeffs, grams, bound, identity


def sos_probe(field, theta, degree, localized, lower, pad, solver):
    _, grams, bound, identity = sos_identity(field, theta, degree, localized)
    constraints = [identity == 0]
    if pad is None:
        constraints.extend(q >> 0 for q in grams)
        objective = cp.Minimize(bound)
    else:
        # Independent interior-feasibility probe for a preassigned upper target.
        margin = cp.Variable()
        constraints += [bound == lower + pad, *(q >> margin*np.eye(q.shape[0]) for q in grams)]
        objective = cp.Maximize(margin)
    problem = cp.Problem(objective, constraints)
    opts = (dict(max_threads=1, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
            if solver == "CLARABEL" else dict(eps=1e-7, max_iters=30000))
    problem.solve(solver=solver, **opts)
    report = {"degree": degree, "ball": localized, "solver": solver, "status": problem.status,
              "blocks": [q.shape[0] for q in grams], "pad_scaled": pad}
    if bound.value is not None:
        scale = 1377/128  # 1/r(1/2)^2; report original dimensionless magnetic energy.
        upper, physical_lower = float(bound.value)*scale, lower*scale
        report.update(B=upper, L=physical_lower, gap=(upper-physical_lower)/max(1,abs(upper)),
                      coef_res=float(np.linalg.norm(identity.value, np.inf)),
                      min_eig=min(float(np.linalg.eigvalsh(q.value)[0]) for q in grams))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theta", nargs="+", default=["2", "3", "4"])
    parser.add_argument("--degrees", nargs="+", type=int, choices=[2, 4], default=[2,4])
    parser.add_argument("--ball", action="store_true")
    parser.add_argument("--pad", type=float, help="fixed upper minus equilibrium energy, scaled units")
    parser.add_argument("--solver", choices=["CLARABEL", "SCS"], default="CLARABEL")
    args = parser.parse_args()
    for value in args.theta:
        theta = sp.Rational(value)
        field = model(theta)
        state, count, residual = equilibria(field)
        lower = float(state[3:] @ state[3:] / 2)
        print(json.dumps({"theta": value, "roots_found": count, "x": state.tolist(),
                          "root_res": residual, "L": lower*1377/128}), flush=True)
        for degree in args.degrees:
            record = sos_probe(field, theta, degree, args.ball, lower, args.pad, args.solver)
            print(json.dumps({"theta": value, **record}), flush=True)


if __name__ == "__main__":
    main()
