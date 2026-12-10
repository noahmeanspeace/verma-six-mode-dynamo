"""Independent exact verifier for the Route C theorem. Python standard library only."""

from fractions import Fraction
from functools import cache
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement
import json
from math import comb, factorial, gcd, lcm
from pathlib import Path


NAMES = "xyzabct"  # t denotes the fixed parameter theta, never ODE time.
FILES = ("sos_upo_cert.json", "upper.json", "lower.json", "sharp.json", "sharp_polynomials.json.gz")
GRAM_MARGIN = Fraction(3, 10**6)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rational(value):
    require(isinstance(value, str), "expected an exact rational string")
    result = Fraction(value)
    require(str(result) == value, "expected a canonical rational")
    return result


def unique_object(items):
    out = dict(items)
    require(len(out) == len(items), "duplicate JSON key")
    return out


def reject_inexact(value):
    raise ValueError(f"inexact JSON number: {value}")


def read_certificates(directory):
    checksums = {}
    for line in (directory / "SHA256SUMS").read_text("ascii").splitlines():
        digest, name = line.split("  ")
        require(name in FILES and name not in checksums, "invalid manifest entry")
        checksums[name] = digest
    require(set(checksums) == set(FILES), "incomplete manifest")
    records = []
    for name in FILES:
        raw = (directory / name).read_bytes()
        require(sha256(raw).hexdigest() == checksums[name], f"SHA-256 mismatch: {name}")
        if name.endswith(".gz"):
            raw = gzip.decompress(raw)
        records.append(
            json.loads(
                raw,
                object_pairs_hook=unique_object,
                parse_float=reject_inexact,
                parse_constant=reject_inexact,
            )
        )
    return records


# A monomial is a sorted tuple of variable indices, with () for the constant.
def polynomial(terms):
    out = {}
    for key, coefficient in terms:
        out[key] = out.get(key, 0) + coefficient
    return {key: c for key, c in out.items() if c}


def linear(*terms):
    return polynomial((key, scale * c) for scale, p in terms for key, c in p.items())


def product(p, q):
    return polynomial((tuple(sorted(k + m)), a * b) for k, a in p.items() for m, b in q.items())


def square(p):
    return product(p, p)


def derivative(p, i):
    terms = []
    for key, c in p.items():
        if i in key:
            j = key.index(i)
            terms.append((key[:j] + key[j + 1 :], key.count(i) * c))
    return polynomial(terms)


def lie(p, field):
    return linear(*[(1, product(derivative(p, i), f)) for i, f in enumerate(field)])


def at_parameter(p, theta):
    return polynomial(
        (tuple(i for i in k if i != 6), c * theta ** k.count(6)) for k, c in p.items()
    )


def named_terms(terms):
    return polynomial(
        (tuple(sorted(NAMES.index(x) for x in word)), rational(value)) for word, value in terms
    )


def weighted_squares(terms):
    summands = []
    for weight, p in terms:
        weight = rational(weight)
        require(weight > 0, "nonpositive square weight")
        summands.append((weight, square(named_terms(p))))
    return linear(*summands)


def check_projection(h, scale):
    """Integrate the three unnormalized trigonometric fields in rational arithmetic."""
    sx, cx, sy, cy, sz, cz = trig = [{(i,): 1} for i in range(6)]
    s2 = linear((2, product(sz, cz)))
    c2 = linear((1, square(cz)), (-1, square(sz)))
    sc, cs = product(sx, cy), product(cx, sy)
    raw = [
        [linear((-1, product(sx, cz))), linear((h, product(sx, sz))), product(cx, sz)],
        [linear((h, product(sy, sz))), linear((-1, product(sy, cz))), product(cy, sz)],
        [
            linear((-1, product(sc, c2))),
            linear((-1, product(cs, c2)), (-2 * h, product(sc, s2))),
            linear((1, product(product(cx, cy), s2)), (h, product(product(sx, sy), c2))),
        ],
    ]

    def partial(p, axis):
        s, c = 2 * axis, 2 * axis + 1
        return linear(
            (1, product(derivative(p, s), trig[c])), (-1, product(derivative(p, c), trig[s]))
        )

    def mean(p):
        total = 0
        for m, value in p.items():
            powers = [m.count(i) for i in range(6)]
            if any(k % 2 for k in powers):
                continue
            for a, b in zip(powers[::2], powers[1::2], strict=True):
                n = (a + b) // 2
                value *= Fraction(
                    factorial(a) * factorial(b),
                    4**n * factorial(a // 2) * factorial(b // 2) * factorial(n),
                )
            total += value
        return total

    idx = range(3)
    norm2 = (4 / (2 + h * h), 4 / (2 + h * h), 16 / (6 + 10 * h * h))
    require(norm2[0] * norm2[1] * norm2[2] * scale == 64, "wrong normalized tensor multiplier")
    expected = {
        (0, 1, 2): -1,
        (0, 2, 1): h * h,
        (1, 0, 2): -1 - 2 * h * h,
        (1, 2, 0): -h * h,
        (2, 0, 1): 1 + 2 * h * h,
        (2, 1, 0): 1,
    }
    for i in idx:
        div = linear(*[(1, partial(raw[i][k], k)) for k in idx])
        require(mean(square(div)) == 0, "basis is not divergence free")
        for component in raw[i]:
            eigen_residual = linear(
                ((2, 2, 6)[i], component), *[(1, partial(partial(component, k), k)) for k in idx]
            )
            require(mean(square(eigen_residual)) == 0, "wrong Laplacian eigenvalue")
        for j in idx:
            inner = sum(mean(product(u, v)) for u, v in zip(raw[i], raw[j]))
            require(inner * norm2[i] == int(i == j), "wrong basis normalization")
            for k in idx:
                tensor = sum(
                    mean(product(product(raw[i][m], raw[j][n]), partial(raw[k][m], n)))
                    for m in idx
                    for n in idx
                )
                require(8 * tensor == expected.get((i, j, k), 0), "advection tensor mismatch")


def verify_model(data):
    require(
        data["system"] == "Verma six-mode MHD" and data["variables"] == list(NAMES),
        "wrong model or coordinates",
    )
    require(
        data["upper_certificate"] == FILES[1] and data["equilibrium_certificate"] == FILES[2],
        "wrong certificate links",
    )
    require(
        data["sharp_certificate"] == FILES[3] and data["sharp_polynomials"] == FILES[4],
        "wrong sharp certificate links",
    )
    require(rational(data["gram_margin"]) == GRAM_MARGIN, "wrong Gram margin")
    h, pm = rational(data["h"]), rational(data["Pm"])
    require((h, pm) == (Fraction(1, 2), 2), "wrong physical parameters")
    scale = rational(data["r_inverse_squared"])
    require(scale == (2 + h * h) ** 2 * (6 + 10 * h * h) / 4, "wrong energy scale")
    check_projection(h, scale)
    lo, hi = map(rational, data["parameter_interval"])
    require((lo, hi) == (3, 6), "wrong forcing interval")

    variables = [{(i,): 1} for i in range(7)]
    velocity, magnetic, theta = variables[:3], variables[3:6], variables[6]
    damping = (2, 2, 6)
    ku = (1 - h * h, 1 + 3 * h * h, -2 * (1 + h * h))
    kb = (1 + h * h, -(1 + h * h), -2 * h * h)
    expected_u, expected_b = [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        expected_u.append(
            linear(
                (ku[i], product(velocity[j], velocity[k])),
                (-ku[i], product(magnetic[j], magnetic[k])),
                (-damping[i], velocity[i]),
                ((1, 2, 0)[i], theta),
            )
        )
        expected_b.append(
            linear(
                (kb[i], product(velocity[j], magnetic[k])),
                (-kb[i], product(magnetic[j], velocity[k])),
                (-damping[i] / pm, magnetic[i]),
            )
        )
    field = [named_terms(p) for p in data["field"]]
    require(field == expected_u + expected_b, "vector field differs from Galerkin equations")
    w = named_terms(data["lyapunov"])
    phi = named_terms(data["scaled_magnetic_energy"])
    half = Fraction(1, 2)
    require(w == linear(*[(half, square(x)) for x in variables[:6]]), "wrong Lyapunov function")
    require(phi == linear(*[(half, square(b)) for b in magnetic]), "wrong observable")
    dw = lie(w, field)
    ball = data["absorption"]
    decay, forcing, radius2 = map(
        rational, (ball["decay_rate"], ball["forcing_coefficient"], ball["uniform_squared_radius"])
    )
    require((decay, forcing, radius2) == (1, Fraction(5, 2), 181), "wrong absorbing ball")
    require(radius2 > 2 * forcing * hi**2 / decay, "limiting ball lacks strict slack")
    require(
        linear((forcing, square(theta)), (-decay, w), (-1, dw))
        == weighted_squares(ball["slack_squares"]),
        "invalid absorption identity",
    )
    base = data["baseline"]
    c = rational(base["scaled_upper_coefficient"])
    require(
        c == Fraction(5, 16)
        and linear((2 * c, square(theta)), (-2, phi), (-1, dw))
        == weighted_squares(base["slack_squares"]),
        "invalid energy baseline",
    )
    return field, phi


def monomial(exp, degree):
    require(
        isinstance(exp, list)
        and len(exp) == 6
        and all(type(e) is int and e >= 0 for e in exp)
        and sum(exp) <= degree,
        "invalid six-variable exponent",
    )
    return tuple(i for i, count in enumerate(exp) for _ in range(count))


def read_bases(data):
    require(len(data) == 2, "expected both parity blocks")
    bases = [[monomial(exp, 2) for exp in group] for group in data]
    powers = [m for degree in range(3) for m in combinations_with_replacement(range(6), degree)]
    for parity, basis in enumerate(bases):
        expected = {m for m in powers if sum(i >= 3 for i in m) % 2 == parity}
        require(len(basis) == len(expected) and set(basis) == expected, "wrong Gram basis")
    return bases


def positive_pivots(matrix):
    """Symmetric Schur complements, in exact rational LDL-transpose elimination."""
    n = len(matrix)
    require(n > 0 and all(len(row) == n for row in matrix), "matrix shape")
    require(
        all(matrix[i][j] == matrix[j][i] for i in range(n) for j in range(i)),
        "Gram matrix is asymmetric",
    )
    work = [row.copy() for row in matrix]
    pivots = []
    for k in range(n):
        pivot = work[k][k]
        require(pivot > 0, f"Gram block has nonpositive LDL pivot {k}")
        pivots.append(pivot)
        for i in range(k + 1, n):
            factor = Fraction(work[i][k], pivot)
            for j in range(k + 1, i + 1):
                work[i][j] -= factor * work[j][k]
    return pivots


def gram_polynomial(basis, data):
    require(len(data) == len(basis), "Gram block dimension")
    matrix = [[rational(x) for x in row] for row in data]
    positive_pivots(matrix)
    shifted = [row.copy() for row in matrix]
    for i in range(len(matrix)):
        shifted[i][i] -= GRAM_MARGIN
    positive_pivots(shifted)
    return polynomial(
        (tuple(sorted(p + q)), matrix[i][j])
        for i, p in enumerate(basis)
        for j, q in enumerate(basis)
    )


def verify_endpoint(bases, blocks, cap, theta, derivative_v, phi):
    require(len(blocks) == len(bases), "missing Gram block")
    lhs = linear((1, {(): cap}), (-1, phi), (-1, at_parameter(derivative_v, theta)))
    rhs = linear(
        *[(1, gram_polynomial(basis, block)) for basis, block in zip(bases, blocks, strict=True)]
    )
    require(lhs == rhs, f"nonzero polynomial residual at theta={theta}")


def verify_upper(data, field, phi):
    bases = read_bases(data["basis"])
    cells = data["cells"]
    require(len(cells) == 48, "upper interval coverage")
    nodes = []
    worst_ratio = 0
    for i, cell in enumerate(cells):
        interval = list(map(rational, cell["interval"]))
        left, right = interval
        require(interval == [3 + Fraction(i, 16), 3 + Fraction(i + 1, 16)], "wrong cell endpoints")
        a, b = map(rational, cell["caps"])
        require(a > 1 and b > 1 and (not nodes or nodes[-1] == a), "invalid cap knots")
        if not nodes:
            nodes.append(a)
        nodes.append(b)
        terms = [(monomial(exp, 4), rational(value)) for exp, value in cell["V"]]
        require(len({m for m, _ in terms}) == len(terms), "repeated auxiliary monomial")
        require(
            all(m and sum(i >= 3 for i in m) % 2 == 0 for m, _ in terms),
            "wrong auxiliary normalization or parity",
        )
        derivative_v = lie(polynomial(terms), field)
        for theta, cap, blocks in zip(interval, (a, b), cell["gram"], strict=True):
            verify_endpoint(bases, blocks, cap, theta, derivative_v, phi)
        slope = (b - a) / (right - left)
        offset = a - slope * left
        points = [left, right]
        if slope and left < -2 * offset / slope < right:
            points.append(-2 * offset / slope)
        for t in points:
            worst_ratio = max(worst_ratio, (slope * t + offset) * 16 / (5 * t * t))
    require(worst_ratio == Fraction(4889365776, 5847640625), "baseline comparison failed")
    return nodes


# Stage B endpoint caps, read as rationals from src/parameter_scan.jsonl.
# Binding this table here makes the verifier independent of exploratory files.
_LOWER_CAPS = (
    167873,
    181040,
    194353,
    207809,
    221406,
    235140,
    249008,
    263009,
    277140,
    291400,
    305786,
    320296,
    334928,
    349682,
    364555,
    379547,
    394656,
    409880,
    425219,
    440671,
    456237,
    471914,
    487701,
    503599,
    519606,
    535722,
    551946,
    568277,
    584715,
    601260,
    617910,
    634665,
    651525,
    668490,
    685559,
    702732,
    720008,
    737387,
    754868,
    772453,
    790139,
    807928,
    825818,
    843810,
    861903,
    880097,
    898393,
    916788,
    935285,
)

# G=4F, in coordinate order (x,y,z,a,b,c), with forcing theta*(4,8,0,0,0,0).
# Each triple in row i gives coefficient * state[j] * state[k] in G_i.
_LOWER_QUADRATIC = (
    ((3, 1, 2), (-3, 4, 5)),
    ((7, 0, 2), (-7, 3, 5)),
    ((-10, 0, 1), (10, 3, 4)),
    ((5, 1, 5), (-5, 4, 2)),
    ((5, 0, 5), (-5, 3, 2)),
    ((2, 3, 1), (-2, 0, 4)),
)
_LOWER_DIAG = (-8, -8, -24, -4, -4, -12)
_LOWER_FORCE = (4, 8, 0, 0, 0, 0)


def _lower_dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _lower_nonlin(x):
    return [sum(v * x[j] * x[k] for v, j, k in terms) for terms in _LOWER_QUADRATIC]


def _lower_derivative(x, linear):
    # DG(x) if linear=True, otherwise DN(x) for N the homogeneous quadratic.
    matrix = [[Fraction(0) for _ in range(6)] for _ in range(6)]
    for i, terms in enumerate(_LOWER_QUADRATIC):
        if linear:
            matrix[i][i] = _LOWER_DIAG[i]
        for v, j, k in terms:
            matrix[i][j] += v * x[k]
            matrix[i][k] += v * x[j]
    return matrix


def _lower_inverse(matrix):
    # Exact augmented elimination, with a nonzero pivot in every column.
    aug = [
        [Fraction(v) for v in row] + [Fraction(i == j) for j in range(6)]
        for i, row in enumerate(matrix)
    ]
    for j in range(6):
        pivot = next((i for i in range(j, 6) if aug[i][j]), None)
        require(pivot is not None, "singular midpoint Jacobian")
        aug[j], aug[pivot] = aug[pivot], aug[j]
        diag = aug[j][j]
        aug[j] = [v / diag for v in aug[j]]
        for i in range(6):
            if i != j and aug[i][j]:
                mult = aug[i][j]
                aug[i] = [v - mult * w for v, w in zip(aug[i], aug[j])]
    return [row[6:] for row in aug]


def _lower_poly_min(poly):
    """Minimum of c0+c1*s+c2*s^2 on the *closed* interval [-1,1]."""
    c0, c1, c2 = poly
    if c2 > 0 and abs(c1) <= 2 * c2:
        return c0 - Fraction(c1 * c1, 4 * c2)
    return c0 + c2 - abs(c1)


def _lower_poly_abs(poly):
    return max(-_lower_poly_min(poly), -_lower_poly_min([-v for v in poly]))


def adjoint_obstruction(m, d, rho, s, half_width, *, b_floor=0, gap_floor=0):
    """Certify strict lower bounds on P_b and P_b/2 - w_b for this closed subcell."""
    center = [u + s * v for u, v in zip(m, d)]
    a = _lower_inverse(_lower_derivative(center, True))
    dn = list(zip(*_lower_derivative(d, False)))
    rows = [2 * sum(abs(v) for v, _, _ in terms) for terms in _LOWER_QUADRATIC]
    q = max(
        half_width * sum(abs(_lower_dot(row, col)) for col in dn)
        + rho * _lower_dot([abs(v) for v in row], rows)
        for row in a
    )
    if q >= 1:
        return False
    # Write w=A^T v, so (A DG(P))^T v = -4 grad(phi)(P).
    v0 = [0, 0, 0] + [-4 * x for x in center[3:]]
    uncertainty = [half_width * abs(x) + rho for x in d[3:]]
    v_error = (4 * sum(uncertainty) + q * sum(map(abs, v0))) / (1 - q)
    col_b = [row[4] for row in a]
    upper_wb = _lower_dot(v0, col_b) + max(map(abs, col_b)) * v_error
    lower_b = center[4] - uncertainty[1]
    return lower_b > b_floor and lower_b / 2 - upper_wb > gap_floor


def exclude_low_degree(field):
    """Injectivity on magnetic-even homogeneous cubics over the rationals via F_101."""
    ideal = [{m: 4 * c for m, c in p.items() if len(m) == 2} for p in field]
    monomials = [
        m for m in combinations_with_replacement(range(6), 3) if sum(i >= 3 for i in m) % 2 == 0
    ]
    pivots = {}
    for m in monomials:
        column = lie({m: 1}, ideal)
        require(all(Fraction(v).denominator == 1 for v in column.values()), "nonintegral rank map")
        column = {key: int(v) % 101 for key, v in column.items() if int(v) % 101}
        while column:
            lead = min(column)
            if lead not in pivots:
                scale = pow(column[lead], -1, 101)
                pivots[lead] = {key: (v * scale) % 101 for key, v in column.items()}
                break
            factor = column[lead]
            for key, v in pivots[lead].items():
                reduced = (column.get(key, 0) - factor * v) % 101
                if reduced:
                    column[key] = reduced
                else:
                    column.pop(key, None)
    require(len(pivots) == len(monomials) == 28, "cubic nullspace may be nontrivial")


def _lower_cell(index, left, right, cap_left, cap_right):
    midpoint = 3 + Fraction(2 * index + 1, 32)
    # s in [-1,1], theta=midpoint+s/32 and p(s)=m+s*d.
    m = [(x + y) / 2 for x, y in zip(left, right)]
    d = [(y - x) / 2 for x, y in zip(left, right)]
    jac = _lower_derivative(m, True)
    inverse = _lower_inverse(jac)
    columns = list(zip(*jac))
    require(
        all(
            _lower_dot(row, col) == int(i == j)
            for i, row in enumerate(inverse)
            for j, col in enumerate(columns)
        ),
        "midpoint inverse identity failed",
    )
    # The three coefficients of G(theta,p(s)); cancellations occur before norms.
    constant = [
        n + k * x + f * midpoint
        for n, k, x, f in zip(_lower_nonlin(m), _LOWER_DIAG, m, _LOWER_FORCE)
    ]
    linear = [_lower_dot(row, d) + Fraction(f, 32) for row, f in zip(jac, _LOWER_FORCE)]
    quadratic = _lower_nonlin(d)
    correction = [
        [-_lower_dot(row, col) for col in (constant, linear, quadratic)] for row in inverse
    ]

    # In error coordinates T_s(e)=e-A G(theta,p(s)+e), T_s(0)=correction(s).
    # DT_s=-A DN(s*d+e). For ||e||_inf<=rho, each term v*x_j*x_k in row
    # ell contributes at most 2*|v|*rho to the absolute row sum of DN(e).
    defect = max(map(_lower_poly_abs, correction))
    rho = 2 * defect + Fraction(1, 10**12)
    dn_columns = list(zip(*_lower_derivative(d, False)))
    hessian_rows = [2 * sum(abs(v) for v, _, _ in terms) for terms in _LOWER_QUADRATIC]
    contraction = max(
        sum(abs(_lower_dot(row, col)) for col in dn_columns)
        + rho * _lower_dot([abs(v) for v in row], hessian_rows)
        for row in inverse
    )
    require(
        contraction < 1 and defect + contraction * rho < rho,
        f"cell {index}: contraction or self-inclusion failed",
    )
    require(min(left[3], right[3]) > rho, f"cell {index}: magnetic polarity")

    # Banach gives a unique root in each closed tube section. The iterates
    # starting at zero converge uniformly in s and hence have continuous limit.
    # Adjacent sections at a knot are concentric, so the smaller section's
    # root belongs to the larger and equals its unique root.
    #
    # Write b=m_B+s*d_B+e_B, e0=T_s(0). A quadratic prediction for |b|^2/2
    # is |m_B+s*d_B|^2/2 + m_B.e0_B(s). Its error is exactly
    # m_B.(e-e0)_B + s*d_B.e_B + |e_B|^2/2. Since ||e-e0||<=q*rho,
    # the absolute error is <= err. This keeps the shared s in the cap
    # comparison, even when energy varies greatly across a cell.
    mag, drift = m[3:], d[3:]
    energy = [_lower_dot(mag, mag) / 2, _lower_dot(mag, drift), _lower_dot(drift, drift) / 2]
    for k, coeffs in enumerate(zip(*correction[3:])):
        energy[k] += _lower_dot(mag, coeffs)
    err = rho * (contraction * sum(map(abs, mag)) + sum(map(abs, drift))) + 3 * rho * rho / 2
    cap = ((cap_right + cap_left) / 2, (cap_right - cap_left) / 2, 0)
    require(
        _lower_poly_min([c - e for c, e in zip(cap, energy)]) > err,
        f"cell {index}: equilibrium could exceed cap",
    )

    # Return the smallest integer k with E > (1-k/10^9)*cap proved by
    # this tube. Positive caps make the predicate monotone.
    def gap_passes(k):
        factor = 1 - Fraction(k, 10**9)
        return _lower_poly_min([e - factor * c for e, c in zip(energy, cap)]) > err

    high = 10**6
    require(gap_passes(high), f"cell {index}: relative gap >= 1/1000 possible")
    low = 0  # Fails by the strict upper comparison just checked.
    while high - low > 1:
        trial = (low + high) // 2
        if gap_passes(trial):
            high = trial
        else:
            low = trial
    return high, rho, contraction


def verify_lower(certificate, upper_cells=None):
    """Raise on any failed check; return exact bounds on success.

    max_gap_ppb / 10^9 bounds (B-E_eq)/B strictly. B here is the Stage B
    interpolant. Both B and the lower bound (1-max_gap_ppb/10^9)*B are in
    scaled units; multiply both by 1377/128 for original magnetic energy.
    upper_cells, when supplied, must be in increasing theta order, with
    entries of type int, str or Fraction in scaled units. A separate upper
    proof must establish B for all trajectories to bound the global optimum.
    """
    fields = {"schema", "node_denominator", "nodes", "cap_numerators"}
    require(type(certificate) is dict and set(certificate) == fields, "lower schema fields")
    require(certificate["schema"] == "p16.magnetic-equilibrium.secants.v1", "lower schema")
    denominator = certificate["node_denominator"]
    require(type(denominator) is int and denominator == 10**9, "lower node units")
    caps = certificate["cap_numerators"]
    require(
        type(caps) is list and all(type(v) is int for v in caps) and tuple(caps) == _LOWER_CAPS,
        "lower caps differ from Stage B",
    )
    caps = [Fraction(v, 100000) for v in caps]
    nodes = certificate["nodes"]
    require(type(nodes) is list and len(nodes) == 49, "lower coverage requires 49 nodes")
    for row in nodes:
        require(
            type(row) is list and len(row) == 6 and all(type(v) is int for v in row),
            "lower node must have six integer coordinates",
        )
    nodes = [[Fraction(v, denominator) for v in row] for row in nodes]
    grid = [3 + Fraction(j, 16) for j in range(49)]
    rows = list(zip(grid[:-1], grid[1:], caps[:-1], caps[1:], strict=True))
    if upper_cells is not None:
        supplied = list(upper_cells)
        require(len(supplied) == len(rows), "upper/lower cell count mismatch")
        for i, (actual, expected) in enumerate(zip(supplied, rows)):
            actual = tuple(actual)
            require(
                len(actual) == 4
                and all(type(v) in (int, str, Fraction) for v in actual)
                and tuple(map(Fraction, actual)) == expected,
                f"cell {i}: upper/lower cap mismatch",
            )
    # Physical cap > 1 makes the project denominator max(1,|B_phys|)=B_phys.
    require(min(caps) * Fraction(1377, 128) > 1, "relative-gap normalization")
    results = [
        _lower_cell(i, nodes[i], nodes[i + 1], b0, b1) for i, (_, _, b0, b1) in enumerate(rows)
    ]
    worst, radius, contraction = map(max, zip(*results))
    return dict(
        cells=len(results),
        max_gap_ppb=worst,
        worst_cell=next(i for i, item in enumerate(results) if item[0] == worst),
        max_radius=radius,
        max_contraction=contraction,
        cap_cells=rows,
        radii=[item[1] for item in results],
    )


# Algebraic branch classification and monotonicity.
def _branch_values(p):
    w = Fraction(2, 15) * (1 - p * p)  # square of the signed magnetic ratio c/a
    d = 18 * p**3 - 36 * p**2 + 112 * p - 49
    h = 108 * p**4 - 243 * p**3 - 730 * p**2 + 1127 * p - 343
    u = 108 * p * (2 - p)
    v = 42 * (16 * p - 7)
    z = 4 * p * (17 - 26 * p)
    j = -18 * p**5 + 148 * p**3 - 134 * p**2 + 49
    return w, d, h, u, v, z, j


def _branch_bernstein(f, n, lo, hi):
    """Expand f symbolically so a mistaken degree bound cannot alias on a grid."""
    q = _sp(f(_sh_affine(lo, hi)))
    controls = _sh_bern(q, n)
    scale = q.d * lcm(*(comb(n, j) for j in range(n + 1)))
    return [Fraction(value, scale) for value in controls]


def _branch_range_data(p):
    w, d, h, u, v, z, j = _branch_values(p)
    # Each pair is numerator and positive denominator, before comparing bounds.
    return {
        "H": (h, 1),
        "x^2": (u * u * w, d * d),
        "y^2": (v * v * w, d * d),
        "z": (z, d),
        "a^2": (48 * h, d * d),
        "b^2": (48 * p * p * h, d * d),
        "c^2": (48 * w * h, d * d),
        "phi": (Fraction(8, 5) * (17 + 13 * p * p) * h, d * d),
        "T'^2": ((Fraction(252, 5) * j) ** 2, w * d**4),
    }


def _branch_energy_derivative_numerator(p):
    _, d, h, *_ = _branch_values(p)
    f = (17 + 13 * p * p) * h
    fp = 26 * p * h + (17 + 13 * p * p) * (432 * p**3 - 729 * p**2 - 1460 * p + 1127)
    return 2 * (54 * p * p - 72 * p + 112) * f - d * fp


def verify_branch():
    """Verify all algebraic identities, root brackets and rational enclosures."""
    p = SharpPoly([0, 1])
    w, d, h, u, v, z, j = _branch_values(p)
    m, t = 48 * h, 378 * p
    residuals = (
        3 * (v * z - p * m) - 8 * u * d + 4 * t * d,
        7 * (u * z - m) - 8 * v * d + 8 * t * d,
        -10 * (u * v * w - p * m) - 24 * z * d,
        5 * (v * w - p * z) - 4 * d,
        5 * (u * w - z) - 4 * p * d,
        2 * (v - p * u) - 12 * d,
        j - (p * (1 - p * p) * (54 * p * p - 72 * p + 112) - (1 - 2 * p * p) * d),
    )
    require(not any(residuals), "polynomial identity")
    require(
        _branch_bernstein(lambda p: _branch_values(p)[-1], 5, Fraction(0), Fraction(1))
        == [49, 49, Fraction(178, 5), Fraction(118, 5), Fraction(139, 5), 45],
        "global monotonicity",
    )

    def theta_squared(p):
        w, d, *_ = _branch_values(p)
        return (378 * p) ** 2 * w / d**2

    split = Fraction(3, 7)
    lo, hi = Fraction(31, 50), Fraction(19, 25)
    require(
        _branch_values(split)[1:3] == (Fraction(-2125, 343), Fraction(-22969, 2401))
        and theta_squared(split) == Fraction(336063168, 4515625) > 36,
        "opposite-sign solution not excluded",
    )
    require(
        10 < _branch_values(lo)[1] < _branch_values(hi)[1] < 24
        and theta_squared(lo) > 36
        and theta_squared(hi) < 9,
        "coverage",
    )
    require(
        Fraction(23, 100) ** 2
        < _branch_values(hi)[0]
        < _branch_values(lo)[0]
        < Fraction(29, 100) ** 2,
        "positive square-root enclosure",
    )

    # name, exact degree for the comparison, two bounds, floors of 1000 times
    # the smallest Bernstein coefficient of each cleared comparison polynomial.
    rows = (
        ("H", 4, 21, 35, 231, 268),
        ("x^2", 6, 1, Fraction(5, 2) ** 2, 43880, 40553),
        ("y^2", 6, 4, Fraction(13, 4) ** 2, 487058, 18445),
        ("z", 3, -Fraction(3, 8), Fraction(1, 4), 320, 540),
        ("a^2", 6, Fraction(4, 3) ** 2, Fraction(15, 4) ** 2, 59955, 75870),
        ("b^2", 6, 1, Fraction(7, 3) ** 2, 49113, 33769),
        ("c^2", 6, Fraction(3, 10) ** 2, Fraction(11, 10) ** 2, 8839, 12840),
        ("phi", 6, Fraction(3, 2), 10, 23284, 18716),
        ("T'^2", 14, 144, 2209, 241257184, 92369268),
    )
    for name, n, lower, upper, floor_left, floor_right in rows:
        for bound, sign, claimed in ((lower, 1, floor_left), (upper, -1, floor_right)):

            def comparison(p):
                num, den = _branch_range_data(p)[name]
                return sign * (num - bound * den)

            coefficients = _branch_bernstein(comparison, n, lo, hi)
            require(min(coefficients) * 1000 // 1 == claimed > 0, f"{name} enclosure")
    # Both degree-8 leading terms cancel in 2D'F-DF' (deg D=3, deg F=6).
    energy_coeffs = _branch_bernstein(_branch_energy_derivative_numerator, 7, lo, hi)
    require(min(energy_coeffs) // 1 == 112107, "magnetic energy monotonicity")
    for t, n, emin, emax in (
        (3, 754917412, 18054015, 18054016),
        (6, 623671304, 100585971, 100585973),
    ):
        left, right = Fraction(n, 10**9), Fraction(n + 1, 10**9)
        require(
            lo < left < right < hi and theta_squared(left) > t * t > theta_squared(right),
            f"theta={t} isolating interval",
        )
        for p in (left, right):
            num, den = _branch_range_data(p)["phi"]
            require(emin < 10**6 * Fraction(1377, 128) * num / den < emax, f"theta={t} energy")


# Sharp auxiliary functions on the reduced Gram bases.
class SharpPoly:
    """One rational polynomial, ascending integer numerators and a shared denominator."""

    __slots__ = ("n", "d")

    def __init__(self, n=(), d=1):
        n = list(n)
        while n and not n[-1]:
            n.pop()
        if not d:
            raise ZeroDivisionError
        g = gcd(d, *n) if n else abs(d)
        if d < 0:
            g = -g
        self.n, self.d = tuple(x // g for x in n), d // g

    def __bool__(self):
        return bool(self.n)

    def __add__(self, other):
        b = _sp(other)
        if not self:
            return b
        if not b:
            return self
        den = lcm(self.d, b.d)
        v = [x * (den // self.d) for x in self.n]
        v.extend([0] * (len(b.n) - len(v)))
        for i, a in enumerate(b.n):
            v[i] += a * (den // b.d)
        return SharpPoly(v, den)

    __radd__ = __add__

    def __neg__(self):
        return SharpPoly([-x for x in self.n], self.d)

    def __sub__(self, other):
        return self + (-_sp(other))

    def __rsub__(self, other):
        return _sp(other) + (-self)

    def __mul__(self, other):
        b = _sp(other)
        if not self or not b:
            return _SP_ZERO
        v = [0] * (len(self.n) + len(b.n) - 1)
        for i, a in enumerate(self.n):
            if a:
                for j, c in enumerate(b.n):
                    v[i + j] += a * c
        return SharpPoly(v, self.d * b.d)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        q = Fraction(scalar)
        return SharpPoly([x * q.denominator for x in self.n], self.d * q.numerator)

    def __pow__(self, n):
        if n == 0:
            return _sp(1)
        if n == 1:
            return self
        half = self ** (n // 2)
        return half * half * (self if n % 2 else 1)

    def constant(self):
        require(len(self.n) <= 1, "expected scalar")
        return Fraction(self.n[0], self.d) if self else Fraction(0)


_SP_ZERO = SharpPoly()


@cache
def _sp_scalar(q):
    return SharpPoly([q.numerator], q.denominator)


def _sp(x):
    return x if isinstance(x, SharpPoly) else _sp_scalar(x)


def _sh_affine(a, b):
    return _sp(a) + SharpPoly([0, 1]) * (b - a)


def _sh_sum(*pairs):
    out = {}
    for factor, state in pairs:
        for mon, val in state.items():
            out[mon] = out.get(mon, _SP_ZERO) + factor * val
    return {k: v for k, v in out.items() if v}


def _sh_mul(a, b):
    out = {}
    for m, v in a.items():
        for n, w in b.items():
            k = tuple(sorted(m + n))
            out[k] = out.get(k, _SP_ZERO) + v * w
    return {k: v for k, v in out.items() if v}


def _sh_d(a, i):
    return {m[: m.index(i)] + m[m.index(i) + 1 :]: v * m.count(i) for m, v in a.items() if i in m}


def _sh_at(a):
    # Positive polarity in the moving chart is (0,0,0,1,0,0).
    return sum((v for m, v in a.items() if all(i == 3 for i in m)), _SP_ZERO)


_SH_JETS = ((0,), (1,), (2,), (3, 3), (3, 4), (3, 5))
_SH_MONS = [
    m
    for n in range(1, 5)
    for m in combinations_with_replacement(range(6), n)
    if sum(i >= 3 for i in m) % 2 == 0
]
_SH_LOW = [m for m in _SH_MONS if len(m) <= 3 and m not in _SH_JETS]


def _sh_model(p):
    """Pull back the six physical equations; Fraction and slack here carry a factor D²."""
    d = 2 * (1 - p * p) / 15
    D = 18 * p**3 - 36 * p * p + 112 * p - 49
    H = 108 * p**4 - 243 * p**3 - 730 * p * p + 1127 * p - 343
    C = 18 * p**5 - 148 * p**3 + 134 * p * p - 49
    M = 48 * H
    X, Y, Z, T = 108 * p * (2 - p), 42 * (16 * p - 7), -4 * p * (26 * p - 17), 378 * p
    A = {(3,): _sp(1)}
    B = {(3,): p, (4,): _sp(1)}
    K = {(3,): _sp(1), (5,): _sp(1)}
    one = {(): _sp(1)}
    U, V, W = [{(): val, (i,): D} for i, val in enumerate((X, Y, Z))]
    sq = lambda a: _sh_mul(a, a)
    f1 = _sh_sum(
        (Fraction(3, 4), _sh_mul(V, W)), (-3 * M / 4, _sh_mul(B, K)), (-2 * D, U), (T * D, one)
    )
    f2 = _sh_sum(
        (Fraction(7, 4), _sh_mul(U, W)), (-7 * M / 4, _sh_mul(A, K)), (-2 * D, V), (2 * T * D, one)
    )
    f3 = _sh_sum((-5 * d / 2, _sh_mul(U, V)), (5 * M / 2, _sh_mul(A, B)), (-6 * D, W))
    ft = _sh_sum((5 * D * d / 4, _sh_mul(V, K)), (-5 * D / 4, _sh_mul(B, W)), (-(D**2), A))
    fh = _sh_sum(
        (5 * D * d / 4, _sh_mul(U, K)), (-5 * D / 4, _sh_mul(A, W)), (-(D**2), B), (-p, ft)
    )
    fk = _sh_sum((D / 2, _sh_mul(A, V)), (-D / 2, _sh_mul(U, B)), (-3 * D**2, K), (-1, ft))
    field = [f1, f2, f3, ft, fh, fk]
    slack = _sh_sum(
        (M * (1 + p * p + d) / 2, one), (-M / 2, sq(A)), (-M / 2, sq(B)), (-M * d / 2, sq(K))
    )
    require(not _sh_at(slack) and all(not _sh_at(f) for f in field), "equilibrium identity")
    # D² times the three homogeneous quadratic ideal invariants.
    uu, vv, ww = [{(i, i): _sp(1)} for i in range(3)]
    ia = _sh_sum((M, sq(A)), (5 * d * D**2 / 7, vv), (D**2 / 2, ww))
    ib = _sh_sum((M, sq(B)), (5 * d * D**2 / 3, uu), (D**2 / 2, ww))
    ic = _sh_sum((d * M, sq(K)), (-2 * d * D**2 / 3, uu), (2 * d * D**2 / 7, vv))
    cross = _sh_sum(*[(1, _sh_mul({(i,): _sp(1)}, m)) for i, m in enumerate((A, B, K))])
    inv = [ia, ib, ic]
    quartics = [_sh_mul(inv[i], inv[j]) for i, j in combinations_with_replacement(range(3), 2)]
    quartics.append(_sh_sum((D**4, sq(cross))))
    return D, H, C, d, field, slack, quartics


@cache
def _sh_gram():
    """Constant rational echelon system for the two vanishing Gram bases."""
    blocks, cols = [], []
    for parity in (0, 1):
        basis = []
        for n in range(3):
            for m in combinations_with_replacement(range(6), n):
                if m in ((), (3,)) or sum(i >= 3 for i in m) % 2 != parity:
                    continue
                basis.append({m: 1, (): -1} if m == (3, 3) else {m: 1})
        blocks.append(basis)
        for i, j in combinations_with_replacement(range(len(basis)), 2):
            col = {}
            for a, v in basis[i].items():
                for b, w in basis[j].items():
                    k = tuple(sorted(a + b))
                    col[k] = col.get(k, 0) + (1 + (i != j)) * v * w
            cols.append(col)
    piv, chosen = {}, set()
    for j in sorted(range(len(cols)), key=lambda i: (len(cols[i]), i)):
        v, expr = dict(cols[j]), {j: Fraction(1)}
        while v:
            m = min(v)
            if m not in piv:
                t = Fraction(v[m])
                piv[m] = (
                    {k: Fraction(c) / t for k, c in v.items()},
                    {k: c / t for k, c in expr.items()},
                )
                chosen.add(j)
                break
            t = v[m]
            for a, b in zip((v, expr), piv[m]):
                for k, c in b.items():
                    a[k] = a.get(k, 0) - t * c
                    if not a[k]:
                        del a[k]
    require(len(piv) == 103 and list(map(len, blocks)) == [15, 11], "Gram face dimension")
    return blocks, cols, piv, [i for i in range(len(cols)) if i not in chosen]


def _sh_horner(coeff, p):
    v = _SP_ZERO
    for a in reversed(coeff):
        v = v * p + a
    return v


def _sh_section(p, free, jets):
    D, H, C, d, field, slack, quartics = _sh_model(p)
    L = -C * D**4
    scale = L * D**2
    blocks, cols, piv, unfixed = _sh_gram()
    require(len(free) == 7 + len(_SH_LOW) + len(unfixed), "seed dimension")
    V = _sh_sum(*[(-C * a, b) for a, b in zip(free[:7], quartics)])
    for m, a in zip(_SH_LOW, free[7:]):
        V[m] = L * a
    for i, m in enumerate(_SH_JETS):
        val = _sh_horner(jets[i], p) - _sh_at(_sh_d(V, i))
        V[m] = val / 2 if i == 3 else val
    # L*D² times the desired residual; this also checks degree-five cancellations.
    rem = _sh_sum((L, slack), *[(-1, _sh_mul(_sh_d(V, i), f)) for i, f in enumerate(field)])
    grams = [_SP_ZERO] * len(cols)
    for j, a in zip(unfixed, free[7 + len(_SH_LOW) :], strict=True):
        grams[j] = scale * a
        for m, c in cols[j].items():
            rem[m] = rem.get(m, _SP_ZERO) - grams[j] * c
    for m in sorted(piv):
        val = rem.get(m, _SP_ZERO)
        if not val:
            continue
        col, expr = piv[m]
        for k, c in col.items():
            rem[k] = rem.get(k, _SP_ZERO) - val * c
        for j, c in expr.items():
            grams[j] = grams[j] + val * c
    require(not any(rem.values()), "unmatched sharp residual coefficient")
    # Independent reconstruction from the final matrix entries.
    rhs = {}
    for a, col in zip(grams, cols):
        for m, c in col.items():
            rhs[m] = rhs.get(m, _SP_ZERO) + a * c
    identity = _sh_sum(
        (L, slack), (-1, rhs), *[(-1, _sh_mul(_sh_d(V, i), f)) for i, f in enumerate(field)]
    )
    require(not identity, "sharp Gram polynomial identity")
    return grams, (D, H, -C, d), V


@cache
def _sh_bern_weights(n):
    # Multiply each degree-n Bernstein coefficient by the same positive integer.
    den = lcm(*(comb(n, j) for j in range(n + 1)))
    return [[comb(i, j) * (den // comb(n, j)) for j in range(i + 1)] for i in range(n + 1)]


def _sh_bern(q, n):
    require(n >= 0 and len(q.n) <= n + 1, "insufficient Bernstein degree")
    return [sum(x * y for x, y in zip(row, q.n)) for row in _sh_bern_weights(n)]


def _sh_pd(entries, n):
    # Bareiss elimination gives successive leading principal determinants.
    a = [[0] * n for _ in range(n)]
    for (i, j), v in zip(combinations_with_replacement(range(n), 2), entries, strict=True):
        a[i][j] = a[j][i] = v
    prev = 1
    for k in range(n):
        pivot = a[k][k]
        if pivot <= 0:
            return False
        for i in range(k + 1, n):
            for j in range(i, n):
                numerator = pivot * a[i][j] - a[i][k] * a[k][j]
                updated, remainder = divmod(numerator, prev)
                require(remainder == 0, "inexact Bareiss division")
                a[j][i] = a[i][j] = updated
        prev = pivot
    return True


def _sh_cell_section(left, right, seed0, seed1, jets, den):
    p = _sh_affine(left, right)
    free = [
        _sh_affine(Fraction(a, den), Fraction(b, den)) for a, b in zip(seed0, seed1, strict=True)
    ]
    return _sh_section(p, free, jets)


def _sh_expanded_header(data):
    compact = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "ascii"
    )
    return {
        "schema": "p16.sharp.expanded.v1",
        "compact_canonical_sha256": sha256(compact).hexdigest(),
        "state_order": ["u", "v", "w", "t", "h", "k"],
        "parameter": "p=left+(right-left)*lambda",
        "V_multiplier": "-C*D^4",
        "Q_multiplier": "-C*D^6",
        "V_monomials": [list(m) for m in _SH_MONS],
        "gram_dimensions": [15, 11],
        "gram_order": "upper triangle, row-major",
        "coefficient_format": "[ascending integer numerators, positive common denominator]",
    }


def _sh_expanded_columns(grams, V):
    return {
        "V": [V.get(m, _SP_ZERO) for m in _SH_MONS],
        "Q_even": grams[:120],
        "Q_odd": grams[120:],
    }


def _sh_check_expanded_cell(cell, left, right, grams, V):
    require(
        type(cell) is dict and set(cell) == {"p", "V", "Q_even", "Q_odd"}, "expanded cell schema"
    )
    require(cell["p"] == [str(left), str(right)], "expanded cell endpoints")
    for name, polys in _sh_expanded_columns(grams, V).items():
        supplied = cell[name]
        require(type(supplied) is list and len(supplied) == len(polys), "expanded block length")
        for pair, q in zip(supplied, polys, strict=True):
            require(
                type(pair) is list
                and len(pair) == 2
                and type(pair[0]) is list
                and type(pair[1]) is int
                and pair[1] == q.d
                and all(type(v) is int for v in pair[0])
                and tuple(pair[0]) == q.n,
                f"expanded {name} polynomial differs from reconstruction",
            )


def _sh_cell(left, right, seed0, seed1, jets, den, expanded=None):
    grams, factors, V = _sh_cell_section(left, right, seed0, seed1, jets, den)
    if expanded is not None:
        _sh_check_expanded_cell(expanded, left, right, grams, V)
    for h in factors:
        require(min(_sh_bern(h, len(h.n) - 1)) > 0, "chart factor sign")
    for size, start in [(15, 0), (11, 120)]:
        polys = grams[start : start + size * (size + 1) // 2]
        # A zero block is a constant zero matrix. Test its single control matrix.
        degree = max(0, max(len(q.n) for q in polys) - 1)
        common = lcm(*(q.d for q in polys))
        vectors = [[v * (common // q.d) for v in _sh_bern(q, degree)] for q in polys]
        for i, mat in enumerate(zip(*vectors)):
            # Strip common content before fraction-free elimination.
            g = gcd(*mat)
            if not g or not _sh_pd([v // g for v in mat], size):
                raise ArithmeticError(
                    f"Gram {size} Bernstein coefficient {i}/{degree} on [{left},{right}]"
                )
    return True


def _sh_theta2(p):
    D = 18 * p**3 - 36 * p * p + 112 * p - 49
    return Fraction(2, 15) * 378**2 * p * p * (1 - p * p) / D**2


def _sh_exact_text(value):
    require(type(value) is str, "expected an exact rational string")
    q = Fraction(value)
    require(str(q) == value, "noncanonical rational")
    return q


def verify_sharp(data, *, expanded=None):
    """Check the full forcing interval and optionally compare an expanded archive."""
    require(
        set(data)
        == {"schema", "theta", "chart", "p_nodes", "seed_denominator", "scaled_adjoint", "seeds"},
        "sharp schema fields",
    )
    require(data["schema"] == "p16.sharp.reduced.v1", "sharp schema")
    chart = json.dumps(data["chart"], sort_keys=True, separators=(",", ":")).encode("ascii")
    require(
        sha256(chart).hexdigest()
        == "35a1d78d459ed4018b7c8102d8f5647422a10edd9cb3ddef439277c8c5a5f133",
        "chart metadata differs from the fixed pullback",
    )
    target = list(map(_sh_exact_text, data["theta"]))
    require(target == [Fraction(3), Fraction(6)], "whole forcing interval required")
    den = data["seed_denominator"]
    require(type(den) is int and den == 10**9, "seed precision")
    jets = [[_sh_exact_text(x) for x in row] for row in data["scaled_adjoint"]]
    require(len(jets) == 6, "adjoint dimension")
    knots = [_sh_exact_text(x) for x in data["p_nodes"]]
    seeds = data["seeds"]
    require(len(knots) == len(seeds) >= 2 and 0 < knots[0] < knots[-1] < 1, "p coverage")
    require(all(all(type(c) is int for c in row) for row in seeds), "integer seeds")
    require(
        _sh_theta2(knots[0]) >= target[1] ** 2 and _sh_theta2(knots[-1]) <= target[0] ** 2,
        "theta coverage",
    )
    if expanded is not None:
        require(type(expanded) is dict and "cells" in expanded, "expanded schema")
        header = {k: v for k, v in expanded.items() if k != "cells"}
        require(
            json.dumps(header, sort_keys=True)
            == json.dumps(_sh_expanded_header(data), sort_keys=True),
            "expanded header differs from the compact certificate",
        )
        require(
            type(expanded["cells"]) is list and len(expanded["cells"]) == len(knots) - 1,
            "expanded coverage",
        )
    for i, (a, b) in enumerate(zip(knots, knots[1:])):
        require(a < b, "p order")
        cell = None
        if expanded is not None:
            cell = expanded["cells"][i]
            require(type(cell) is dict, "missing expanded cell")
        _sh_cell(a, b, seeds[i], seeds[i + 1], jets, den, expanded=cell)
    return {"theta": data["theta"], "p_cells": len(knots) - 1, "reduced_gram_sizes": [15, 11]}


def check_sharp_pullback(field, phi):
    """Transform the verified physical model term by term, before imposing any Gram identity."""
    p = SharpPoly([0, 1])
    D, H, _, d, chart_field, slack, _ = _sh_model(p)
    radicand = 48 * H
    # Each physical coordinate is its numerator below, divided by D and multiplied
    # by the indicated powers of sqrt(d) and sqrt(48H). theta is the seventh entry.
    numerators = [
        {(): 108 * p * (2 - p), (0,): D},
        {(): 42 * (16 * p - 7), (1,): D},
        {(): 4 * p * (17 - 26 * p), (2,): D},
        {(3,): 1},
        {(3,): p, (4,): 1},
        {(3,): 1, (5,): 1},
        {(): 378 * p},
    ]
    s_power = (1, 1, 0, 0, 0, 1, 1)
    mag_power = (0, 0, 0, 1, 1, 1, 0)

    def substitute(poly, s_out, mag_out, d_power):
        result = {}
        for m, coefficient in poly.items():
            us = sum(s_power[i] for i in m) - s_out
            um = sum(mag_power[i] for i in m) - mag_out
            require(
                min(us, um, d_power - len(m)) >= 0 and us % 2 == um % 2 == 0,
                "uncancelled chart radical or denominator",
            )
            factor = coefficient * d ** (us // 2) * radicand ** (um // 2) * D ** (d_power - len(m))
            term = {(): _sp(1)}
            for i in m:
                term = _sh_mul(term, numerators[i])
            result = _sh_sum((1, result), (factor, term))
        return result

    transformed = [
        substitute(f, s_power[i], mag_power[i], 2 + mag_power[i]) for i, f in enumerate(field)
    ]
    transformed[4] = _sh_sum((1, transformed[4]), (-p, transformed[3]))
    transformed[5] = _sh_sum((1, transformed[5]), (-1, transformed[3]))
    for lhs, rhs in zip(transformed, chart_field, strict=True):
        require(not _sh_sum((1, lhs), (-1, rhs)), "sharp vector field pullback")
    energy = substitute(phi, 0, 0, 2)
    expected = _sh_sum((1, {(): _sh_at(energy)}), (-1, energy))
    require(not _sh_sum((1, expected), (-1, slack)), "sharp magnetic energy pullback")


def verify(directory):
    metadata, upper, lower, sharp, expanded = read_certificates(directory)
    field, phi = verify_model(metadata)
    for i, terms in enumerate(_LOWER_QUADRATIC):
        # The contraction calculation uses G=4f in precisely the upper-proof coordinates.
        entries = [(tuple(sorted((j, k))), v) for v, j, k in terms]
        entries.extend([((i,), _LOWER_DIAG[i]), ((6,), _LOWER_FORCE[i])])
        require(polynomial(entries) == linear((4, field[i])), "lower/upper model mismatch")
    caps = verify_upper(upper, field, phi)
    ts = [3 + Fraction(i, 16) for i in range(49)]
    rows = zip(ts[:-1], ts[1:], caps[:-1], caps[1:], strict=True)
    report = verify_lower(lower, rows)
    require(report["max_gap_ppb"] <= 457614, "claimed uniform energy gap failed")
    require(report["max_radius"] < Fraction(344, 10**6), "claimed tube radius failed")
    require(report["max_contraction"] < Fraction(68, 1000), "claimed contraction factor failed")
    exclude_low_degree(field)
    nodes = [[Fraction(x, lower["node_denominator"]) for x in row] for row in lower["nodes"]]
    for i, (n, l, r) in enumerate(
        zip(metadata["adjoint_subcells"], nodes[:-1], nodes[1:], strict=True)
    ):
        require(type(n) is int and 1 <= n <= 8, "invalid adjoint subdivision count")
        m = [(x + y) / 2 for x, y in zip(l, r)]
        d = [(y - x) / 2 for x, y in zip(l, r)]
        rho = report["radii"][i]
        for k in range(n):
            require(
                adjoint_obstruction(
                    m, d, rho, Fraction(2 * k + 1, n) - 1, Fraction(1, n),
                    b_floor=Fraction(10838, 10000), gap_floor=Fraction(52, 10000),
                ),
                f"adjoint obstruction failed on cell {i}, subcell {k}",
            )
    verify_branch()
    check_sharp_pullback(field, phi)
    require(isinstance(expanded, dict), "explicit sharp polynomial archive required")
    report["sharp"] = verify_sharp(sharp, expanded=expanded)
    return report


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent / "certificates")
    print("VERIFIED: PASS")
