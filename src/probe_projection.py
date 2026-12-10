"""Stage A/B source probe for Verma et al., Phys. Rev. E 78, 036409 (2008).

Run with Python and SymPy. No inputs, files written, or numerical solver.
Source page: https://home.iitk.ac.in/~mkv/Site/Publications_files/PRE_2008_dynamo.pdf#page=2
Compare the earlier typesetting: https://arxiv.org/pdf/0801.2656#page=2
Book, Eqs. (23.7) and (23.32): https://doi.org/10.1017/9781316810019.024

Use k0=1, a 2*pi-periodic cube, volume-mean inner product and viscous
time tau=nu*k0**2*t. Differentiate the printed trigonometric fields before
averaging. Print the general-h comparison and the h=1/2, Pm=2 coefficients.
"""

from functools import cache
from itertools import product
from math import factorial, prod

import sympy as s


coords = s.symbols("x y z", real=True)
h = s.Symbol("h", real=True)
trig_generators = tuple(f(q) for q in coords for f in (s.sin, s.cos))


@cache
def angular_mean(a, b):
    """Period mean of sin(t)**a cos(t)**b via the even-power beta integral."""
    if a % 2 or b % 2:
        return s.S.Zero
    m, n = a // 2, b // 2
    return s.Rational(factorial(a) * factorial(b),
                      4**(m+n) * factorial(m) * factorial(n) * factorial(m+n))


def mean(expr):
    """Expand double angles, then integrate each separable monomial exactly."""
    poly = s.Poly(s.expand_trig(expr), *trig_generators)
    return s.factor(sum(coeff * prod(angular_mean(a, b)
                                     for a, b in zip(powers[::2], powers[1::2]))
                        for powers, coeff in poly.terms()))


def basis():
    z = coords[2]
    sx, sy, sz = map(s.sin, coords)
    cx, cy, cz = map(s.cos, coords)
    s2, c2 = s.sin(2*z), s.cos(2*z)
    # Raw columns and positive prefactors in Eqs. (4)-(6) of the journal PDF.
    raw = [s.Matrix([-sx*cz, h*sx*sz, cx*sz]),
           s.Matrix([h*sy*sz, -sy*cz, cy*sz]),
           s.Matrix([-sx*cy*c2, -cx*sy*c2 - 2*h*sx*cy*s2,
                     cx*cy*s2 + h*sx*sy*c2])]
    short = 2 / s.sqrt(2 + h**2)
    return raw, (short, short, 4 / s.sqrt(6 + 10*h**2))


def check_zero(label, expr):
    residual = s.simplify(expr)
    if residual != 0:
        raise ValueError(f"{label}: residual {residual}")


def check_helicity(raw, scale, jac):
    """Independent sign check on the h=1 MHD branch, PRE (34), (37), (39)-(40)."""
    curls = [s.Matrix([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])
             for d in jac]
    helicity = s.Matrix(3, 3, lambda i, j: s.simplify(
        (scale[i]*scale[j]*mean(raw[i].dot(curls[j]))).subs(h, 1)))
    print("h=1, <e_i, curl e_j>:", helicity.tolist())
    u2, b3 = s.symbols("u2 b3", real=True)
    u = s.Matrix([0, u2, 0])
    b = s.Matrix([s.sqrt(3)*b3, 0, b3])
    print("PRE (37) MHD branch helicities, in units of (u*)^2 k0:",
          s.expand(u.dot(helicity*u)), s.expand(b.dot(helicity*b)))


def main():
    raw, scale = basis()
    modes = range(3)
    jac = [v.jacobian(coords) for v in raw]
    for i in modes:
        check_zero(f"divergence of mode {i+1}", jac[i].trace())
    gram = s.Matrix(3, 3, lambda i, j: mean(raw[i].dot(raw[j])))
    norm = s.diag(*scale)
    gram_unit = (norm * gram * norm).applyfunc(s.factor)
    print("Raw Gram diagonal:", list(gram.diagonal()))
    print("Normalized Gram matrix:", gram_unit.tolist())
    # The searchable text of book (23.7) has reversed first two raw fields
    # with prefactors 1/sqrt(2). This checks that reading conditionally.
    book_scale = s.diag(-1/s.sqrt(2), -1/s.sqrt(2), 4/s.sqrt(6))
    print("Book (23.7), if read literally at h=0, Gram diagonal (C,D,A):",
          list((book_scale * gram.subs(h, 0) * book_scale).diagonal()))
    diffusion = s.zeros(3)
    tensor = {}
    for j in modes:
        lap = sum((raw[j].diff(q, 2) for q in coords), s.zeros(3, 1))
        for i in modes:
            check_zero(f"Gram {i+1},{j+1}", gram_unit[i, j] - int(i == j))
            diffusion[i, j] = s.factor(scale[i]*scale[j] * mean(raw[i].dot(lap)))
            for k in modes:
                # T_ijk = <e_i, (e_j . grad)e_k>, including repeated indices.
                adv = jac[k] * raw[j]
                tensor[i, j, k] = s.factor(scale[i]*scale[j]*scale[k]
                                            * mean(raw[i].dot(adv)))

    # Infer the common factor from the sum of the two advections in row 3.
    r = s.factor((tensor[2, 0, 1] + tensor[2, 1, 0]) / (2*(1+h**2)))
    r_printed = 2 / ((2+h**2) * s.sqrt(6+10*h**2))
    check_zero("r(h) vs PRE", r - r_printed)
    print("r(h) from projection:", r)
    print("Nonzero T_ijk / r (indices start at 1):")
    for (i, j, k), coefficient in sorted(tensor.items()):
        if coefficient != 0:
            print(f"  {i+1}{j+1}{k+1}: {s.factor(coefficient / r)}")

    u = s.Matrix(s.symbols("u1:4"))
    b = s.Matrix(s.symbols("b1:4"))
    f1, f2 = s.symbols("f1 f2", nonzero=True)
    force = gram_unit * s.Matrix([f1, f2, 0])
    pm = s.Symbol("Pm", positive=True)
    ideal_u, ideal_b = s.zeros(3, 1), s.zeros(3, 1)
    for i, j, k in product(modes, repeat=3):
        t = tensor[i, j, k]
        ideal_u[i] += t * (b[j]*b[k] - u[j]*u[k])
        ideal_b[i] += t * (b[j]*u[k] - u[j]*b[k])
    check_zero("ideal total energy derivative", u.dot(ideal_u) + b.dot(ideal_b))
    check_zero("ideal cross helicity derivative", u.dot(ideal_b) + b.dot(ideal_u))
    projected = (ideal_u + diffusion*u + force).col_join(ideal_b + diffusion*b/pm)

    # Independent transcription of PRE (12)-(17). Each induction bracket
    # uses the cyclic order (j,k)=(2,3),(3,1),(1,2), including in Eq. (16).
    velocity = [1-h**2, 1+3*h**2, -2*(1+h**2)]
    magnetic = [1+h**2, -(1+h**2), -2*h**2]
    decay = (2, 2, 6)
    for i in modes:
        j, k = (i+1) % 3, (i+2) % 3
        rhs_u = r_printed*velocity[i]*(u[j]*u[k] - b[j]*b[k])
        rhs_b = r_printed*magnetic[i]*(u[j]*b[k] - b[j]*u[k])
        check_zero(f"PRE ({12+i})", projected[i] - rhs_u + decay[i]*u[i] - (f1, f2, 0)[i])
        check_zero(f"PRE ({15+i})", projected[3+i] - rhs_b + decay[i]*b[i]/pm)

    special = {h: s.Rational(1, 2), pm: 2}
    print("Projection minus PRE (12)-(17): six identically zero polynomials.")
    print("h=1/2, Pm=2; f1*f2 != 0, f3=0")
    print("Mode prefactors:", [v.subs(special) for v in scale])
    print("r =", r.subs(special), "   1/r^2 =", (1/r**2).subs(special))
    print("Cyclic velocity coefficients / r:", [v.subs(special) for v in velocity])
    print("Cyclic magnetic coefficients / r:", [v.subs(special) for v in magnetic])
    print("Velocity and magnetic diffusion diagonals:",
          list(diffusion.diagonal()), list((diffusion/pm).subs(special).diagonal()))
    check_helicity(raw, scale, jac)


if __name__ == "__main__":
    main()
