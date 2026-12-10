"""Generate reduced-face quartic sharp certificates. Run with Python, CVXPY,
Clarabel, NumPy, SciPy and SymPy. Candidate search is numerical; the published
certificate is checked from its JSON representation by the standard-library checker.
"""

import argparse
from fractions import Fraction as F
from functools import cache
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import verify as ck


DEST = ROOT / "certificates" / "sharp.json"
EXPANDED = DEST.with_name("sharp_polynomials.json.gz")
DEN = 10**9
LOCAL = (F(6917, 10000), F(6925, 10000))
FULL = (F(6236, 10000), F(755, 1000))


def adjoint_coefficients():
    """Interpolate the six components of (-C D^4)g; all identities are rechecked."""
    import sympy as sy

    values = []
    for i in range(2, 24):
        D, _, C, _, field, slack, _ = ck._sh_model(ck._sp(i))
        jac = sy.Matrix([[ck._sh_at(ck._sh_d(f, j)).constant() for j in range(6)] for f in field])
        rhs = sy.Matrix([ck._sh_at(ck._sh_d(slack, j)).constant() for j in range(6)])
        values.append([F(a) * (-C * D**4).constant() for a in jac.T.inv() * rhs])
    poly = ck.SharpPoly([0, 1])
    result = []
    for column in zip(*values):
        diff = list(column)
        weight = ck._sp(1)
        val = ck._sp(0)
        for j in range(len(diff)):
            val += weight * diff[0]
            diff = [b - a for a, b in zip(diff, diff[1:])]
            weight = weight * (poly - 2 - j) / (j + 1)
        result.append([F(a, val.d) for a in val.n])
    return result


@cache
def seed(p):
    import cvxpy as cp
    import numpy as np
    from scipy.linalg import qr
    from scipy.sparse import csc_matrix

    D, _, _, _, field, slack, quartics = ck._sh_model(ck._sp(p))
    D = D.constant()
    field = [{m: v.constant() / D**2 for m, v in f.items()} for f in field]
    slack = {m: v.constant() / D**2 for m, v in slack.items()}
    cols = []
    for mon in ck._SH_MONS:
        col = {}
        for j in set(mon):
            rest = list(mon)
            rest.remove(j)
            for m, v in field[j].items():
                k = tuple(sorted(tuple(rest) + m))
                col[k] = col.get(k, 0) + mon.count(j) * v
        cols.append(col)
    blocks, gram_cols, _, free_gram = ck._sh_gram()
    cols.extend(gram_cols)
    rows = sorted(set(slack).union(*cols))
    a = np.array([[float(col.get(row, 0)) for col in cols] for row in rows])
    b = np.array([float(slack.get(row, 0)) for row in rows])
    scale = np.linalg.norm(a, axis=1)
    scale[scale == 0] = 1
    a_scaled = a / scale[:, None]
    _, r, piv = qr(a_scaled.T, mode="economic", pivoting=True)
    active = piv[abs(r.diagonal()) > 1e-10]
    v = cp.Variable(len(ck._SH_MONS))
    grams = [cp.Variable((len(block), len(block)), symmetric=True) for block in blocks]
    vec = cp.hstack([v, *[g[np.triu_indices(g.shape[0])] for g in grams]])
    margin = cp.Variable()
    constraints = [
        csc_matrix(a_scaled[active]) @ vec == (b / scale)[active],
        *[g >> margin * np.eye(g.shape[0]) for g in grams],
    ]
    prob = cp.Problem(cp.Maximize(margin), constraints)
    prob.solve(solver="CLARABEL", max_threads=1, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    if vec.value is None or margin.value <= 0:
        raise RuntimeError(f"no facial seed for p={p}, status={prob.status}")
    mons = [m for m in ck._SH_MONS if len(m) == 4]
    mat = np.array(
        [[float(col.get(m, ck._sp(0)).constant() / D**4) for col in quartics] for m in mons]
    )
    pos = {m: i for i, m in enumerate(ck._SH_MONS)}
    alpha = np.linalg.lstsq(mat, v.value[[pos[m] for m in mons]], rcond=None)[0]
    entries = [
        *alpha,
        *[v.value[pos[m]] for m in ck._SH_LOW],
        *[vec.value[len(ck._SH_MONS) + j] for j in free_gram],
    ]
    print(f"seed p={p}, exploratory margin {margin.value:.6g}", flush=True)
    return [int(round(float(x) * DEN)) for x in entries]


CHART = {
    "state_order": ["u", "v", "w", "t", "h", "k"],
    "original_order": ["x", "y", "z", "a", "b", "c"],
    "s_squared": "2*(1-p^2)/15",
    "s_sign": 1,
    "D": "18*p^3-36*p^2+112*p-49",
    "H": "108*p^4-243*p^3-730*p^2+1127*p-343",
    "C": "18*p^5-148*p^3+134*p^2-49",
    "M": "48*H/D^2",
    "theta": "378*p*s/D",
    "physical_state": [
        "s*(108*p*(2-p)/D+u)",
        "s*(42*(16*p-7)/D+v)",
        "-4*p*(26*p-17)/D+w",
        "sqrt(M)*t",
        "sqrt(M)*(p*t+h)",
        "s*sqrt(M)*(t+k)",
    ],
    "scaled_observable": "(a^2+b^2+c^2)/2",
    "physical_energy_multiplier": "1377/128",
    "residual_multiplier": "-C*D^6",
    "auxiliary_multiplier": "-C*D^4",
    "basis": "degree <=2, combinations_with_replacement(state_order), even/odd magnetic parity; omit 1,t; replace t^2 by t^2-1",
    "free_seed_order": "six lexicographic products of Ia,Ib,Ic; normalized cross-helicity square; nonjet degree <=3; nonpivot entries of the even then odd upper triangles",
}


def certify_cell(a, b, jets, depth=0):
    s0, s1 = seed(a), seed(b)
    try:
        ck._sh_cell(a, b, s0, s1, jets, DEN)
        print(f"exact closed cell [{a}, {b}]", flush=True)
        return [a, b]
    except ArithmeticError:
        if depth >= 12:
            raise
    mid = (a + b) / 2
    return certify_cell(a, mid, jets, depth + 1)[:-1] + certify_cell(mid, b, jets, depth + 1)


def document(nodes, jets):
    return {
        "schema": "p16.sharp.reduced.v1",
        "theta": ["3", "6"],
        "chart": CHART,
        "p_nodes": [str(v) for v in nodes],
        "seed_denominator": DEN,
        "scaled_adjoint": [[str(a) for a in row] for row in jets],
        "seeds": [seed(p) for p in nodes],
    }


def expand(data):
    """Expand a compact witness and check the complete pair before writing either file."""
    nodes = list(map(F, data["p_nodes"]))
    jets = [[F(x) for x in row] for row in data["scaled_adjoint"]]
    expanded = ck._sh_expanded_header(data)
    expanded["cells"] = []
    for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
        grams, _, V = ck._sh_cell_section(
            a, b, data["seeds"][i], data["seeds"][i + 1], jets, data["seed_denominator"]
        )
        cell = {"p": [str(a), str(b)]}
        for name, polys in ck._sh_expanded_columns(grams, V).items():
            cell[name] = [[list(q.n), q.d] for q in polys]
        expanded["cells"].append(cell)
    raw = (json.dumps(expanded, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")
    output = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=output, compresslevel=6, mtime=0) as target:
        target.write(raw)
    compressed = output.getvalue()
    ck.verify_sharp(data, expanded=json.loads(gzip.decompress(compressed)))
    return compressed


def write_artifact(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)
    print(f"{path.name}: {len(payload)} bytes, SHA256 {sha256(payload).hexdigest()}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--expand-existing",
        action="store_true",
        help="expand and verify the existing full sharp.json without re-solving",
    )
    args = ap.parse_args()
    if args.expand_existing:
        write_artifact(EXPANDED, expand(json.loads(DEST.read_bytes())))
        return
    jets = adjoint_coefficients()
    local = certify_cell(*LOCAL, jets)
    left = certify_cell(FULL[0], LOCAL[0], jets)
    right = certify_cell(LOCAL[1], FULL[1], jets)
    data = document(left[:-1] + local + right[1:], jets)
    compact = (json.dumps(data, ensure_ascii=True, indent=1) + "\n").encode("ascii")
    expanded = expand(data)
    write_artifact(DEST, compact)
    write_artifact(EXPANDED, expanded)


if __name__ == "__main__":
    main()
