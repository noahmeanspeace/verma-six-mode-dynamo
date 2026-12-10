from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import verify as v


ROOT = Path(v.__file__).resolve().parent
DATA = ROOT / "certificates"


def load(name):
    return json.loads((DATA / name).read_bytes())


@pytest.fixture(scope="module")
def upper():
    return load("upper.json")


@pytest.fixture(scope="module")
def model():
    return v.verify_model(load("sos_upo_cert.json"))


@pytest.mark.parametrize("value", [0.5, 1, True, "1/0", "0.5", "2/4"])
def test_noncanonical_rationals(value):
    with pytest.raises((ValueError, ZeroDivisionError)):
        v.rational(value)


@pytest.mark.parametrize("bad", [
    {"h": "1"}, {"Pm": "1/2"}, {"r_inverse_squared": "128/1377"},
    {"parameter_interval": ["3", "5"]}, {"gram_margin": "0"},
    {"scaled_magnetic_energy": [["aa", "1/2"], ["bb", "1/2"]]},
    {"lyapunov": [["xx", "1"]]},
])
def test_model_is_bound_to_the_theorem(bad):
    with pytest.raises(ValueError):
        v.verify_model(load("sos_upo_cert.json") | bad)


def test_sign_in_induction_equation():
    data = load("sos_upo_cert.json")
    data["field"][5][0][1] = "-1/2"
    with pytest.raises(ValueError, match="Galerkin"):
        v.verify_model(data)


@pytest.mark.parametrize(("section", "field", "value"), [
    ("absorption", "uniform_squared_radius", "180"),
    ("absorption", "slack_squares", [["-1", [["x", "1"]]]]),
    ("baseline", "slack_squares", [["2", [["x", "1"]]]]),
])
def test_energy_proof_rejects_changes(section, field, value):
    data = load("sos_upo_cert.json")
    data[section][field] = value
    with pytest.raises(ValueError):
        v.verify_model(data)


def test_zero_magnetic_subspace_and_absorbing_sphere(model):
    field, _ = model
    for component in field[3:]:
        assert all(any(3 <= i <= 5 for i in key) for key in component)
    # For theta=6 the differential bound on the outer sphere is strictly negative.
    assert -Q(181, 2) + Q(5, 2)*6**2 == -Q(1, 2)


def test_exact_ldl_including_tiny_pivot():
    tiny = Q(1, 10**100)
    assert v.positive_pivots([[1, 1], [1, 1+tiny]]) == [1, tiny]
    for last in [1, 1-tiny]:
        with pytest.raises(ValueError, match="pivot"):
            v.positive_pivots([[1, 1], [1, last]])


@pytest.mark.parametrize("matrix", [[], [[1, 0]], [[1, 1], [0, 1]], [[0, 1], [1, 0]]])
def test_invalid_gram_matrices(matrix):
    with pytest.raises(ValueError):
        v.positive_pivots(matrix)


def test_zero_shifted_pivot():
    with pytest.raises(ValueError, match="pivot"):
        v.gram_polynomial([()], [[str(v.GRAM_MARGIN)]])


def test_polynomial_derivative_counts_multiplicity_and_parameter():
    p = {(0, 0, 0, 6): Q(2, 3)}
    assert v.derivative(p, 0) == {(0, 0, 6): 2}
    assert v.at_parameter(v.derivative(p, 0), Q(7, 2)) == {(0, 0): 7}
    assert v.lie({(6,): 1}, [{(): 42}]*6) == {}


@pytest.mark.parametrize("kind", ["repeated", "missing", "wrong_parity", "fractional_exponent"])
def test_gram_basis_integrity(upper, kind):
    basis = deepcopy(upper["basis"])
    if kind == "repeated":
        basis[0][-1] = basis[0][0]
    elif kind == "missing":
        basis.pop()
    elif kind == "wrong_parity":
        basis[0][0], basis[1][0] = basis[1][0], basis[0][0]
    else:
        basis[0][0][0] = 0.5
    with pytest.raises(ValueError):
        v.read_bases(basis)


@pytest.mark.parametrize("kind", ["missing_cell", "short_cell", "wrong_cap",
                                  "tiny_gram_edit", "quintic", "missing_right_gram"])
def test_upper_rejects_broken_certificates(upper, model, kind):
    data = {"basis": upper["basis"], "cells": list(upper["cells"])}
    first = data["cells"][0] = deepcopy(data["cells"][0])
    if kind == "missing_cell":
        data["cells"].pop()
    elif kind == "short_cell":
        first["interval"][1] = "3"
    elif kind == "wrong_cap":
        first["caps"][1] = str(Q(first["caps"][1]) + Q(1, 10**20))
    elif kind == "tiny_gram_edit":
        matrix = first["gram"][0][0]
        matrix[0][0] = str(Q(matrix[0][0]) + Q(1, 10**50))
    elif kind == "quintic":
        # Add x^4 to V. Its Lie derivative has x^3 yz and x^3 bc terms.
        exp = [4, 0, 0, 0, 0, 0]
        potential = {tuple(m): Q(c) for m, c in first["V"]}
        potential[tuple(exp)] = potential.get(tuple(exp), 0) + 1
        first["V"] = [[list(m), str(c)] for m, c in potential.items()]
    else:
        first["gram"].pop()
    with pytest.raises(ValueError):
        v.verify_upper(data, *model)


@pytest.mark.parametrize("index", [0, 10, 47])
def test_cell_interpolation_as_a_polynomial_identity(upper, model, index):
    field, phi = model
    cell = upper["cells"][index]
    bases = v.read_bases(upper["basis"])
    left, right = map(Q, cell["interval"])
    a, b = map(Q, cell["caps"])
    potential = v.polynomial((v.monomial(m, 4), Q(c)) for m, c in cell["V"])
    dv = v.lie(potential, field)
    for s in [Q(0), Q(2, 7), Q(1)]:
        theta, cap = (1-s)*left+s*right, (1-s)*a+s*b
        blocks = [[[str((1-s)*Q(x)+s*Q(y)) for x, y in zip(row1, row2, strict=True)]
                   for row1, row2 in zip(block1, block2, strict=True)]
                  for block1, block2 in zip(*cell["gram"], strict=True)]
        v.verify_endpoint(bases, blocks, cap, theta, dv, phi)


def test_published_values_at_theta_four(upper):
    left_cell, right_cell = upper["cells"][15:17]
    u = Q(right_cell["caps"][0])
    assert Q(left_cell["caps"][1]) == u
    alpha = Q(1377, 128)
    assert alpha*5*4**2/16 == Q("53.7890625")
    assert alpha*u*(1-Q(457614, 10**9)) == Q("42.436923878707065")
    assert alpha*(u-v.GRAM_MARGIN) == Q("42.4563202265625")


def test_homogeneous_cubic_map_requires_all_28_pivots(model):
    field, _ = model
    v.exclude_low_degree(field)
    with pytest.raises(ValueError, match="nullspace"):
        v.exclude_low_degree([{} for _ in field])


def test_adjoint_obstruction_needs_a_resolved_parameter_cell():
    data = load("lower.json")
    a, b = [[Q(x, data["node_denominator"]) for x in row] for row in data["nodes"][:2]]
    u0, u1 = [Q(n, 100000) for n in data["cap_numerators"][:2]]
    _, rho, _ = v._lower_cell(0, a, b, u0, u1)
    m, d = [(x+y)/2 for x, y in zip(a, b)], [(y-x)/2 for x, y in zip(a, b)]
    assert not v.adjoint_obstruction(m, d, rho, Q(0), Q(1))
    for k in range(8):
        assert v.adjoint_obstruction(m, d, rho, Q(2*k+1, 8)-1, Q(1, 8))


@pytest.mark.parametrize("bad", [
    "0"*64 + "  upper.json\n", "0"*64 + "  ../upper.json\n",
    ("0"*64 + "  upper.json\n")*2,
])
def test_incomplete_ambiguous_or_traversing_manifest(tmp_path, bad):
    (tmp_path / "SHA256SUMS").write_text(bad, encoding="ascii")
    with pytest.raises(ValueError, match="manifest"):
        v.read_certificates(tmp_path)


def test_verifier_runs_without_site_packages_from_another_directory(tmp_path):
    result = subprocess.run([sys.executable, "-I", "-S", "-O", str(ROOT / "verify.py")],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "VERIFIED: PASS"


@pytest.mark.parametrize("rehash", [False, True])
def test_modified_certificate_is_rejected_by_cli(tmp_path, rehash):
    copy = tmp_path / "certificates"
    shutil.copytree(DATA, copy)
    shutil.copyfile(ROOT / "verify.py", tmp_path / "verify.py")
    path = copy / v.FILES[0]
    data = json.loads(path.read_bytes())
    data["field"][0][0][1] = "-3/4"
    path.write_bytes(json.dumps(data).encode("ascii"))
    if rehash:
        (copy / "SHA256SUMS").write_text("".join(
            f"{sha256((copy / name).read_bytes()).hexdigest()}  {name}\n" for name in v.FILES
        ), encoding="ascii")
    result = subprocess.run([sys.executable, "-I", "-S", "-O", str(tmp_path / "verify.py")],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "VERIFIED: PASS" not in result.stdout
    assert ("Galerkin" if rehash else "SHA-256") in result.stderr
