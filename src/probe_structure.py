"""Stage B controls: affine obstructions and a finite-window counterexample probe."""
import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

from probe_mhd import X, model


def homogeneous_rank(field):
    columns = [sp.Poly(f, *X).as_dict() for f in field]
    rows = sorted(set().union(*columns))
    return sp.Matrix([[col.get(m, 0) for col in columns] for m in rows]).rank()


def main():
    dilation = sp.Symbol("s")
    scaled = {x: dilation*x for x in X}
    quadratic = [sp.expand(f.xreplace(scaled)).coeff(dilation, 2) for f in model(0)]
    l96 = [X[i-1]*(X[(i+1) % 6] - X[i-2]) for i in range(6)]
    for name, field in (("six-mode MHD", quadratic), ("six-site Lorenz-96", l96)):
        candidates = [x*y for i, x in enumerate(X) for y in X[i:]]
        derivatives = [sum(q.diff(x)*f for x,f in zip(X,field)) for q in candidates]
        print(name, "quadratic image span =", homogeneous_rank(field),
              "homogeneous quadratic first-integral dimension =", 21-homogeneous_rank(derivatives))
    theta = 4
    rhs = sp.lambdify(X, model(theta), "numpy")
    def extended_rhs(_, state):
        magnetic = state[3:6]
        return [*rhs(*state[:6]), (1377/256)*(magnetic @ magnetic)]

    for start in ([1, 2, -1, 0, 0, 0], [1, 2, -1, 1e-8, 0, 0],
                  [0, 0, 0, 15, -10, 20], [1, 2, -1, 1, 1, 1]):
        sol = solve_ivp(extended_rhs, (0, 60), [*start, 0], method="DOP853",
                        t_eval=[0,1,40,60], rtol=1e-10, atol=1e-12)
        if not sol.success:
            raise RuntimeError(sol.message)
        _, first, late_start, late_end = sol.y[-1]
        print("start", start, "mean [0,1] =", first, "mean [40,60] =", (late_end-late_start)/20)


if __name__ == "__main__":
    main()
