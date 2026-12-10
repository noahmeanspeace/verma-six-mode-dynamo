"""Generate the 48 exact two-endpoint SOS certificates for scaled magnetic energy.

Run from the checkout with python -B src/generate_upper.py.
Only the candidate search uses floating point. The scan supplies the caps verbatim.
"""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import cvxpy as cp
import numpy as np
import sympy as sp

from probe_mhd import X, ZERO, model, monomials, sos_identity


SRC = Path(__file__).resolve().parent
GRID = 10**10
POWERS = [p for p in monomials(6, 4) if any(p) and sum(p[3:]) % 2 == 0]
BASIS = [[p for p in monomials(6, 2) if sum(p[3:]) % 2 == parity]
         for parity in (0, 1)]


def quantize(value):
    return F(round(float(value) * GRID), GRID)


@lru_cache(maxsize=2)
def lie_columns(theta):
    """Exact coefficient dictionaries of grad(X^p) dot f_theta, in POWERS order."""
    field = [sp.Poly(f, *X, domain=sp.QQ).terms() for f in model(sp.Rational(theta))]
    columns = []
    for p in POWERS:
        column = defaultdict(F)
        for k, multiplicity in enumerate(p):
            if multiplicity:
                for q, coeff in field[k]:
                    exponent = tuple(p[i] + q[i] - (i == k) for i in range(6))
                    column[exponent] += multiplicity * F(coeff)
        columns.append(column)
    return columns


def quartic_pivot_rules():
    """Each pivot coefficient is a rational linear combination of free coefficients."""
    cols = [i for i, p in enumerate(POWERS) if sum(p) == 4]
    quintics = [p for p in monomials(6, 5) if sum(p) == 5 and sum(p[3:]) % 2 == 0]
    row = {p: i for i, p in enumerate(quintics)}
    columns = lie_columns(F(0))  # Only the quadratic part of the field contributes.
    entries = {(row[p], j): v for j, i in enumerate(cols)
               for p, v in columns[i].items() if p in row and v}
    matrix = sp.SparseMatrix(len(row), len(cols), entries)
    reduced, pivots = matrix.rref()
    free = sorted(set(range(len(cols))) - set(pivots))
    return {cols[k]: [(cols[j], -F(reduced[r, j])) for j in free if reduced[r, j]]
            for r, k in enumerate(pivots)}


def solve_candidate(interval, caps):
    shared = None
    margin = cp.Variable()
    constraints, endpoints = [], []
    for theta, cap in zip(interval, caps, strict=True):
        t = sp.Rational(theta)
        shared, blocks, bound, identity = sos_identity(model(t), t, 4, False, shared)
        constraints.extend([bound == float(cap), identity == 0])
        constraints.extend(q >> margin * np.eye(q.shape[0]) for q in blocks)
        endpoints.append(blocks)
    problem = cp.Problem(cp.Maximize(margin), constraints)
    problem.solve(solver="CLARABEL", max_threads=1, tol_feas=1e-9,
                  tol_gap_abs=1e-9, tol_gap_rel=1e-9)
    if shared.value is None or any(q.value is None for blocks in endpoints for q in blocks):
        raise ValueError(f"No SDP candidate for {interval}: {problem.status}")
    return shared.value, [[q.value for q in blocks] for blocks in endpoints]


def target_polynomial(theta, cap, potential):
    target = defaultdict(F, {ZERO: cap})
    for k in range(3, 6):
        target[tuple(2 * (i == k) for i in range(6))] -= F(1, 2)
    for v, col in zip(potential, lie_columns(theta), strict=True):
        if v:
            for p, coeff in col.items():
                target[p] -= v * coeff
    return {p: value for p, value in target.items() if value}


def gram_groups():
    """Upper-triangular slots contributing to each monomial and their weights."""
    groups = defaultdict(list)
    for b, basis in enumerate(BASIS):
        for i, p in enumerate(basis):
            for j in range(i, len(basis)):
                q = basis[j]
                exponent = tuple(a + c for a, c in zip(p, q))
                groups[exponent].append((b, i, j, 1 if i == j else 2))
    return groups


def check_pd(matrix):
    """Exact LDL^T pivots by successive symmetric Schur complements."""
    a = [row.copy() for row in matrix]
    for k in range(len(a)):
        pivot = a[k][k]
        if pivot <= 0:
            raise ValueError(f"Nonpositive LDL pivot at index {k}: {pivot}")
        for i in range(k+1, len(a)):
            factor = a[k][i] / pivot
            for j in range(i, len(a)):
                a[i][j] -= factor * a[k][j]


def correct_grams(target, candidates, groups):
    missing = target.keys() - groups.keys()
    if missing:
        raise ValueError(f"Nonzero coefficients outside Gram support: {sorted(missing)}")
    grams = [[[F(0) for _ in basis] for _ in basis] for basis in BASIS]
    for p, slots in groups.items():
        rounded = [quantize(candidates[b][i, j]) for b, i, j, _ in slots]
        weights = [w for _, _, _, w in slots]
        residual = target.get(p, 0) - sum(w*v for w, v in zip(weights, rounded))
        correction = residual / sum(weights)
        for (b, i, j, _), v in zip(slots, rounded):
            grams[b][i][j] = grams[b][j][i] = v + correction

    # Re-expand the full matrices, counting both symmetric entries explicitly.
    expanded = defaultdict(F)
    for basis, gram in zip(BASIS, grams, strict=True):
        check_pd(gram)
        for p, row in zip(basis, gram, strict=True):
            for q, value in zip(basis, row, strict=True):
                expanded[tuple(a+b for a, b in zip(p, q))] += value
    if {p: v for p, v in expanded.items() if v} != target:
        raise ValueError("Exact Gram coefficient mismatch")
    return [[[str(v) for v in row] for row in block] for block in grams]


def read_scan():
    rows = [json.loads(line) for line in (SRC / "parameter_scan.jsonl").read_text(
        encoding="utf-8").splitlines()]
    if len(rows) != 48:
        raise ValueError("Expected 48 scan rows")
    previous_cap = None
    for k, row in enumerate(rows):
        interval = tuple(map(F, (row["left"], row["right"])))
        caps = tuple(map(F, row["caps_scaled"]))
        if interval != (3 + F(k, 16), 3 + F(k+1, 16)) or len(caps) != 2:
            raise ValueError(f"Unexpected interval or cap count at scan row {k+1}")
        if previous_cap is not None and previous_cap != caps[0]:
            raise ValueError(f"Discontinuous cap at {interval[0]}")
        previous_cap = caps[1]
        yield interval, caps


def main():
    scan = list(read_scan())
    rules = quartic_pivot_rules()
    groups = gram_groups()
    print(f"Quartic kernel: {len(rules)} pivots among "
          f"{sum(sum(p) == 4 for p in POWERS)} coefficients", flush=True)
    cells = []
    for k, (interval, caps) in enumerate(scan, start=1):
        candidate, endpoints = solve_candidate(interval, caps)
        potential = [quantize(v) for v in candidate]
        for pivot, expansion in rules.items():
            potential[pivot] = sum((w * potential[j] for j, w in expansion), F(0))
        grams = []
        for theta, cap, blocks in zip(interval, caps, endpoints, strict=True):
            target = target_polynomial(theta, cap, potential)
            grams.append(correct_grams(target, blocks, groups))
        cells.append({"interval": list(map(str, interval)), "caps": list(map(str, caps)),
                      "V": [[p, str(v)] for p, v in zip(POWERS, potential) if v],
                      "gram": grams})
        print(f"{k:2d}/48 [{interval[0]}, {interval[1]}] exact identities and PD", flush=True)
    payload = (json.dumps({"basis": BASIS, "cells": cells}, separators=(",", ":"))
               + "\n").encode("ascii")
    output = SRC.parent / "certificates" / "upper.json"
    output.write_bytes(payload)
    print(f"SHA-256 {sha256(payload).hexdigest()}  {output.name}")


if __name__ == "__main__":
    main()
