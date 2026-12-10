"""Exact regressions for the shipped sharp certificate and its root verifier."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
import gzip
from itertools import permutations, product
import json
from math import comb, lcm, prod
from pathlib import Path
import unittest
from unittest.mock import patch

import verify as v


def evaluate(poly, x):
    return sum(F(c, poly.d)*x**j for j, c in enumerate(poly.n))


def determinant(a):
    """Independent Leibniz expansion for the small test matrices."""
    total = 0
    for order in permutations(range(len(a))):
        inversions = sum(x > y for i, x in enumerate(order) for y in order[i+1:])
        total += (-1)**inversions * prod(row[j] for row, j in zip(a, order))
    return total


class SharpArithmeticTests(unittest.TestCase):
    def test_parameter_endpoints_and_rejected_degenerate_ratios(self):
        for theta, k in [(3, 754917412), (6, 623671304)]:
            left, right = F(k, 10**9), F(k+1, 10**9)
            self.assertGreater(v._sh_theta2(left), theta**2)
            self.assertLess(v._sh_theta2(right), theta**2)
        for ratio in (F(-1), F(1)):
            self.assertEqual(v._branch_values(ratio)[0], 0)
            self.assertNotEqual(17*ratio, 26)
        self.assertLess(v._branch_values(F(0))[2], 0)
        # z can pass through zero while the branch and its chart remain regular.
        w, d, h, _, _, z, _ = v._branch_values(F(17, 26))
        self.assertEqual(z, 0)
        self.assertTrue(min(w, d, h) > 0)

    def test_changed_original_field_fails_sharp_coordinate_pullback(self):
        data = Path(__file__).resolve().parents[1] / "certificates" / "sos_upo_cert.json"
        field, phi = v.verify_model(json.loads(data.read_bytes()))
        field[4] = dict(field[4])
        field[4][(0, 5)] += F(1, 10**40)
        with self.assertRaisesRegex(ValueError, "vector field pullback"):
            v.check_sharp_pullback(field, phi)

    def test_polynomial_normalization_and_arithmetic(self):
        p, q = v.SharpPoly([6, -9, 0], -12), v.SharpPoly([2, 0, -1], 5)
        self.assertEqual((p.n, p.d), ((-2, 3), 4))
        self.assertEqual(((p-p).n, (p-p).d), ((), 1))
        self.assertEqual((q**0).constant(), 1)
        expr = (p+q)**3 / F(-2, 7) - p*q
        self.assertLessEqual(len(expr.n), 7)
        for j in range(7):  # degree <= 6; seven distinct rational values determine it
            x = F(j-3, 5)
            a, b = F(-1, 2)+F(3, 4)*x, (2-x*x)/5
            self.assertEqual(evaluate(expr, x), (a+b)**3 / F(-2, 7) - a*b)
        with self.assertRaises(ZeroDivisionError):
            _ = p / 0

    def test_bernstein_reconstruction_with_degree_elevation(self):
        for coeffs, den, degree in [([], 1, 0), ([7], 5, 4), ([1, -8, 8], 3, 2),
                                    ([15, -3, 0, 1], -7, 7)]:
            q = v.SharpPoly(coeffs, den)
            controls = v._sh_bern(q, degree)
            self.assertEqual(len(controls), degree+1)
            scale = q.d*lcm(*(comb(degree, j) for j in range(degree+1)))
            for k in range(degree+2):
                t = F(k, degree+1)
                reconstructed = sum(F(b, scale)*comb(degree, j)*t**j*(1-t)**(degree-j)
                                    for j, b in enumerate(controls))
                self.assertEqual(reconstructed, evaluate(q, t))

    def test_bareiss_signs_match_independent_principal_minors(self):
        # The packed lower-right entries matter after the first Schur step.
        for a, b, c, d, e, f in product((-1, 0, 2), repeat=6):
            reference = [[a, b, c], [b, d, e], [c, e, f]]
            expected = all(determinant([row[:k] for row in reference[:k]]) > 0
                           for k in (1, 2, 3))
            self.assertEqual(v._sh_pd((a, b, c, d, e, f), 3), expected)
        huge = 2**240
        for delta in (-1, 0, 1):
            self.assertEqual(v._sh_pd((huge, huge, huge+delta), 2), delta > 0)

    def test_reduced_basis_vanishes_at_both_polarities(self):
        blocks, _, pivots, free = v._sh_gram()
        self.assertEqual((list(map(len, blocks)), len(pivots), len(free)), ([15, 11], 103, 83))
        for parity, basis in enumerate(blocks):
            for monomials in basis:
                self.assertTrue(all(sum(i >= 3 for i in m) % 2 == parity for m in monomials))
                for s in (-1, 1):
                    state = (0, 0, 0, s, 0, 0)
                    value = sum(c*prod(state[i] for i in m) for m, c in monomials.items())
                    self.assertEqual(value, 0)

    def test_cell_rejects_interior_failure_with_two_positive_endpoints(self):
        # Isolate the last stage of _sh_cell using diagonal polynomial blocks.
        # The first diagonal entry 1-8t(1-t) equals 1 at both ends and -1 at t=1/2.
        grams = [v.SharpPoly([int(i == j)]) for n in (15, 11)
                 for i in range(n) for j in range(i, n)]
        grams[0] = v.SharpPoly([1, -8, 8])
        with patch.object(v, "_sh_section", return_value=(grams, (v.SharpPoly([1]),), {})):
            with self.assertRaisesRegex(ArithmeticError, "Gram 15 Bernstein coefficient 1/2"):
                v._sh_cell(F(0), F(1), [], [], [], 1)


class ShippedSharpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = Path(__file__).resolve().parents[1] / "certificates"
        cls.cert = json.loads((cls.directory / "sharp.json").read_bytes())
        with gzip.open(cls.directory / "sharp_polynomials.json.gz", "rt", encoding="ascii") as f:
            cls.expanded = json.load(f)

    def test_full_certificate_checks_every_bernstein_control_matrix(self):
        sizes = Counter()
        check = v._sh_pd

        def count(entries, size):
            sizes[size] += 1
            return check(entries, size)

        with patch.object(v, "_sh_pd", side_effect=count):
            result = v.verify(self.directory)["sharp"]
        self.assertEqual(result["theta"], ["3", "6"])
        self.assertEqual(result["p_cells"], 9)
        self.assertEqual(result["reduced_gram_sizes"], [15, 11])
        self.assertEqual(sizes, {15: 261, 11: 252})

    def test_reject_missing_coverage_and_local_scope(self):
        shortened = self.cert | {"p_nodes": self.cert["p_nodes"][1:],
                                 "seeds": self.cert["seeds"][1:]}
        with self.assertRaisesRegex(ValueError, "coverage"):
            v.verify_sharp(shortened)
        with self.assertRaisesRegex(ValueError, "whole forcing interval"):
            v.verify_sharp(self.cert | {"theta": ["1997/500", "2003/500"]})

    def test_adjoint_corruption_breaks_exact_identity(self):
        data = deepcopy(self.cert)
        col = data["scaled_adjoint"][0]
        col[0] = str(F(col[0])+1)
        with self.assertRaisesRegex(ValueError, "unmatched sharp residual coefficient"):
            v.verify_sharp(data)

    def test_seed_corruption_breaks_gram_positivity(self):
        data = deepcopy(self.cert)
        data["seeds"][0] = [0]*len(data["seeds"][0])
        with self.assertRaisesRegex(ArithmeticError, "Gram 15 Bernstein coefficient"):
            v.verify_sharp(data)

    def test_chart_and_exact_inputs_bound_to_certificate(self):
        chart = self.cert["chart"] | {"physical_energy_multiplier": "1"}
        with self.assertRaisesRegex(ValueError, "chart metadata"):
            v.verify_sharp(self.cert | {"chart": chart})
        for value in (0.625, "3118/5000"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                v.verify_sharp(self.cert | {"p_nodes": [value, *self.cert["p_nodes"][1:]]})

    def test_expanded_coefficients_match_exact_reconstruction(self):
        first, *rest = self.expanded["cells"]
        for block in ("V", "Q_even", "Q_odd"):
            polys = list(first[block])
            i = next(i for i, (nums, _) in enumerate(polys) if nums)
            nums, den = polys[i]
            polys[i] = [[nums[0]+1, *nums[1:]], den]
            data = self.expanded | {"cells": [first | {block: polys}, *rest]}
            with self.subTest(block=block), self.assertRaisesRegex(ValueError, f"expanded {block}"):
                v.verify_sharp(self.cert, expanded=data)
        with self.assertRaisesRegex(ValueError, "missing expanded cell"):
            v.verify_sharp(self.cert, expanded=self.expanded | {"cells": [None, *rest]})


if __name__ == "__main__":
    unittest.main()
