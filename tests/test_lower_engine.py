"""Regression tests against the integrated standard-library verifier."""

from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import unittest

import verify as v


DATA = Path(__file__).resolve().parents[1] / "certificates"


class LowerEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (DATA / "lower.json").read_bytes()
        cls.cert = json.loads(cls.raw)

    def test_distributed_certificate(self):
        self.assertEqual(sha256(self.raw).hexdigest(),
                         "c6e89736cb66ad944d208e85a4b18d86cc4d3b5a3a18a9cf90e268de400c0884")
        result = v.verify_lower(self.cert)
        self.assertEqual((result["cells"], result["worst_cell"]), (48, 0))
        self.assertLessEqual(result["max_gap_ppb"], 457614)
        self.assertLess(result["max_radius"], Q(343442, 10**9))
        self.assertLess(result["max_contraction"], Q(67700211, 10**9))

    def test_equations_match_projected_field_coefficientwise(self):
        field, _ = v.verify_model(json.loads((DATA / "sos_upo_cert.json").read_bytes()))
        for i, terms in enumerate(v._LOWER_QUADRATIC):
            coefficients = {tuple(sorted((j, k))): c for c, j, k in terms}
            coefficients[(i,)] = v._LOWER_DIAG[i]
            if v._LOWER_FORCE[i]:
                coefficients[(6,)] = v._LOWER_FORCE[i]
            self.assertEqual(coefficients, {m: 4*c for m, c in field[i].items()})

    def test_minimum_handles_interior_boundary_exterior_and_flat_quadratics(self):
        for coeffs, expected in [
                ((0, 1, 1), Q(-1, 4)), ((0, -2, 1), -1), ((0, -3, 1), -2),
                ((3, -4, 0), -1), ((3, 0, 0), 3), ((0, -1, -1), -2)]:
            with self.subTest(coeffs=coeffs):
                self.assertEqual(v._lower_poly_min(coeffs), expected)

    def test_singular_inverse_rejected(self):
        with self.assertRaisesRegex(ValueError, "singular"):
            v._lower_inverse([[0] * 6 for _ in range(6)])

    def test_reject_wrong_magnetic_root_or_interior_branch_switch(self):
        for switch in (0, 20):
            cert = deepcopy(self.cert)
            for row in cert["nodes"][switch:]:
                row[3:] = [-x for x in row[3:]]
            with self.subTest(switch=switch), self.assertRaises(ValueError):
                v.verify_lower(cert)

    def test_missing_endpoint_or_inexact_node_rejected(self):
        nodes = self.cert["nodes"]
        with self.assertRaisesRegex(ValueError, "coverage"):
            v.verify_lower(self.cert | {"nodes": nodes[:-1]})
        for row in (nodes[4][:-1], [1.0, *nodes[4][1:]], [True, *nodes[4][1:]]):
            bad = nodes.copy()
            bad[4] = row
            with self.assertRaisesRegex(ValueError, "six integer coordinates"):
                v.verify_lower(self.cert | {"nodes": bad})

    def test_cap_binding_including_endpoints_and_physical_units(self):
        caps = [Q(x, 100000) for x in self.cert["cap_numerators"]]
        rows = [(3+Q(i, 16), 3+Q(i+1, 16), a, b)
                for i, (a, b) in enumerate(zip(caps, caps[1:]))]
        self.assertEqual(v.verify_lower(self.cert, rows)["cap_cells"], rows)
        for index, column, replacement in [(0, 0, Q(3) + Q(1, 1024)), (47, 1, Q(599, 100)),
                                            (13, 2, caps[13]*Q(1377, 128)),
                                            (7, 3, float(caps[8]))]:
            bad = [list(row) for row in rows]
            bad[index][column] = replacement
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "cap mismatch"):
                v.verify_lower(self.cert, bad)
        cert = deepcopy(self.cert)
        cert["cap_numerators"][-1] += 1
        with self.assertRaisesRegex(ValueError, "differ from Stage B"):
            v.verify_lower(cert)


if __name__ == "__main__":
    unittest.main()
