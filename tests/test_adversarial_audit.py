"""Stage D attacks and an independent exact replay of the expanded sharp witness."""

from fractions import Fraction
import gzip
from itertools import combinations_with_replacement
import json
from math import comb, gcd, lcm, prod
from pathlib import Path

import pytest

import verify


ARCHIVE = Path(__file__).resolve().parents[1] / "certificates" / "sharp_polynomials.json.gz"


@pytest.mark.parametrize("zero_size", [15, 11])
def test_zero_reduced_block_is_never_strictly_positive(monkeypatch, zero_size):
    # Isolate the positivity step, after coefficient matching. Leave the other block PD.
    entries = [
        verify.SharpPoly([int(i == j and size != zero_size)])
        for size in (15, 11)
        for i, j in combinations_with_replacement(range(size), 2)
    ]
    monkeypatch.setattr(verify, "_sh_section", lambda *args: (entries, (verify._sp(1),), {}))
    with pytest.raises(ArithmeticError, match=f"Gram {zero_size} Bernstein coefficient 0/0"):
        verify._sh_cell(Fraction(0), Fraction(1), [], [], [], 1)


def test_degree_underestimate_cannot_hide_an_interior_negative_value():
    def polynomial(t):
        return 1 - 8*t*(1-t)

    assert polynomial(0) == polynomial(1) == 1 and polynomial(Fraction(1, 2)) == -1
    with pytest.raises(ValueError, match="degree"):
        verify._branch_bernstein(polynomial, 1, Fraction(0), Fraction(1))
    with pytest.raises(ValueError, match="degree"):
        verify._sh_bern(verify.SharpPoly([1, -8, 8]), 0)
    assert verify._branch_bernstein(polynomial, 2, Fraction(0), Fraction(1)) == [1, -3, 1]


def test_common_zero_set_forces_all_six_equilibrium_conditions():
    blocks, *_ = verify._sh_gram()
    functions = blocks[0] + blocks[1]
    for i in (0, 1, 2, 4, 5):
        assert {(i,): 1} in functions
    assert {(3, 3): 1, (): -1} in functions


def test_magnetic_even_cubics_have_no_invariant_in_the_ideal_field():
    flint = pytest.importorskip("flint")
    ctx = flint.fmpz_mpoly_ctx.get(("x", "y", "z", "a", "b", "c"))
    state = ctx.gens()
    x, y, z, a, b, c = state
    ideal = (3*(y*z-b*c), 7*(x*z-a*c), -10*(x*y-a*b),
             5*(y*c-b*z), 5*(x*c-a*z), 2*(a*y-x*b))
    columns = []
    for m in combinations_with_replacement(range(6), 3):
        if sum(i >= 3 for i in m) % 2 == 0:
            monomial = prod(state[i] for i in m)
            columns.append(sum(monomial.derivative(i)*f for i, f in enumerate(ideal)).to_dict())
    exponents = sorted(set().union(*columns))
    matrix = flint.fmpz_mat([[column.get(e, 0) for column in columns] for e in exponents])
    assert matrix.ncols() == 28
    assert (matrix.transpose()*matrix).det() % 103 == 2


def test_squared_forcing_equation_has_an_inadmissible_real_root():
    left, right = Fraction(1, 3), Fraction(3, 8)

    def sextic_at_four(p):
        D = 18*p**3 - 36*p**2 + 112*p - 49
        return 95256*p**2*(1-p**2) - 80*D**2

    assert sextic_at_four(left)*sextic_at_four(right) < 0
    # Thus even this interval contains a real root. H<0 throughout forbids a^2>0.
    assert 108*right**4 - 243*left**3 - 730*left**2 + 1127*right - 343 < 0


@pytest.mark.parametrize("theta,p_floor,energy_floor", [
    (3, 754917412551246, 18054015454),
    (4, 692095472365254, 42443518217),
    (6, 623671304500327, 100585972100),
])
def test_isolating_bracket_in_original_energy_units(theta, p_floor, energy_floor):
    signs = []
    for num in (p_floor, p_floor+1):
        p = Fraction(num, 10**15)
        D = 18*p**3 - 36*p**2 + 112*p - 49
        H = 108*p**4 - 243*p**3 - 730*p**2 + 1127*p - 343
        assert Fraction(31, 50) < p < Fraction(19, 25)
        signs.append(95256*p**2*(1-p**2) - 5*theta**2*D**2)
        # Magnetic energy from the three squared physical coordinates, Sec. 7.
        M = 48*H/D**2
        energy = Fraction(1377, 256)*M*(1+p**2+2*(1-p**2)/15)
        assert energy_floor < 10**9*energy < energy_floor+1
    assert signs[0] > 0 > signs[1]


@pytest.fixture(scope="module")
def archive():
    with gzip.open(ARCHIVE, "rt", encoding="ascii") as source:
        return json.load(source)


# These replay tests read only the expanded witness and implement the proof
# independently of verify.py and the generator. FLINT is an optional audit backend.
def test_archive_identity_over_all_seven_indeterminates(archive):
    flint = pytest.importorskip("flint")
    ctx = flint.fmpq_mpoly_ctx.get(("lambda", "u", "v", "w", "t", "h", "k"))
    lam, *states = ctx.gens()
    u, v, w, t, h, k = states
    one = ctx.constant(1)
    zero = ctx.constant(0)

    def unpack(pair):
        nums, den = pair
        return ctx.from_dict({(j, 0, 0, 0, 0, 0, 0): flint.fmpq(n, den)
                              for j, n in enumerate(nums) if n})

    def monomial(m):
        return prod((states[i] for i in m), start=one)

    basis = [[], []]
    for degree in (1, 2):
        for m in combinations_with_replacement(range(6), degree):
            if m != (3,):
                parity = sum(i >= 3 for i in m) % 2
                basis[parity].append(monomial(m) - int(m == (3, 3)))

    for cell in archive["cells"]:
        left, right = map(flint.fmpq, cell["p"])
        p = left + (right-left)*lam
        d = 2*(1-p**2)/15
        D = 18*p**3 - 36*p**2 + 112*p - 49
        H = 108*p**4 - 243*p**3 - 730*p**2 + 1127*p - 343
        L = (-18*p**5 + 148*p**3 - 134*p**2 + 49)*D**4
        N = 48*H
        # U,V,Z and A,B,K are the translated velocity and magnetic numerators.
        U = 108*p*(2-p) + D*u
        V = 42*(16*p-7) + D*v
        Z = 4*p*(17-26*p) + D*w
        A, B, K = t, p*t+h, t+k
        ft = 5*D*(d*V*K-B*Z)/4 - D**2*A
        field = (
            3*(V*Z-N*B*K)/4 - 2*D*U + 378*p*D,
            7*(U*Z-N*A*K)/4 - 2*D*V + 756*p*D,
            -5*(d*U*V-N*A*B)/2 - 6*D*Z,
            ft, 5*D*(d*U*K-A*Z)/4 - D**2*B - p*ft,
            D*(A*V-U*B)/2 - 3*D**2*K - ft,
        )
        potential = sum((unpack(q)*monomial(m) for q, m in
                         zip(cell["V"], archive["V_monomials"], strict=True)), zero)
        slack = L*N*(1+p**2+d-A**2-B**2-d*K**2)/2
        residual = slack - sum(potential.derivative(i+1)*f for i, f in enumerate(field))
        for name, block in zip(("Q_even", "Q_odd"), basis, strict=True):
            pairs = combinations_with_replacement(range(len(block)), 2)
            for (i, j), q in zip(pairs, cell[name], strict=True):
                residual -= (1 if i == j else 2)*unpack(q)*block[i]*block[j]
        assert residual == zero, cell["p"]


def test_all_archived_principal_minors_with_independent_exact_determinants(archive):
    flint = pytest.importorskip("flint")
    controls = minors = 0
    for cell in archive["cells"]:
        for name, size, n in (("Q_even", 15, 28), ("Q_odd", 11, 27)):
            entries = cell[name]
            assert max(len(nums)-1 for nums, _ in entries) == n
            common = lcm(*(den for _, den in entries))
            # [z^k](1+z)^n Q(z/(1+z)) equals binomial(n,k) times control k.
            for k in range(n+1):
                weights = [comb(n-j, k-j) for j in range(k+1)]
                packed = [(common // den)*sum(a*b for a, b in zip(nums, weights))
                          for nums, den in entries]
                content = gcd(*packed)
                assert content > 0
                matrix = [[0]*size for _ in range(size)]
                pairs = combinations_with_replacement(range(size), 2)
                for (i, j), value in zip(pairs, packed, strict=True):
                    matrix[i][j] = matrix[j][i] = value // content
                for order in range(1, size+1):
                    minor = flint.fmpz_mat([row[:order] for row in matrix[:order]])
                    assert minor.det() > 0, (cell["p"], name, k, order)
                    minors += 1
                controls += 1
    assert (controls, minors) == (513, 6687)


def test_adjoint_degree_obstruction_from_the_archived_sharp_potential(archive):
    # Section 6 encloses w_b using equilibrium tubes. A sharp potential has the
    # same unique adjoint gradient at P. Re-evaluate w_b < b/2 in its own chart.
    flint = pytest.importorskip("flint")
    lam = flint.fmpq_poly([0, 1])
    for cell in archive["cells"]:
        left, right = map(flint.fmpq, cell["p"])
        p = left + (right-left)*lam
        H = 108*p**4 - 243*p**3 - 730*p**2 + 1127*p - 343
        D = 18*p**3 - 36*p**2 + 112*p - 49
        J = -18*p**5 + 148*p**3 - 134*p**2 + 49
        # At P+ only t=1 survives after differentiating in h (index 4).
        grad_h = flint.fmpq_poly()
        for m, (nums, den) in zip(archive["V_monomials"], cell["V"], strict=True):
            if m.count(4) == 1 and all(i in (3, 4) for i in m):
                grad_h += flint.fmpq_poly(nums) / den
        # grad_h = L*sqrt(M)*w_b, b=p*sqrt(M), L=J*D^4, M=48H/D^2.
        difference = 24*p*J*D**2*H - grad_h
        n = difference.degree()
        controls = [sum(difference[j]*comb(i, j)/comb(n, j) for j in range(i+1))
                    for i in range(n+1)]
        assert min(controls) > 0, cell["p"]
