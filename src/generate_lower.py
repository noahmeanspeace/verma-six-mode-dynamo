"""Generate rational secant nodes for the h=1/2, Pm=2 magnetic branch.

Run this file from any working directory. Generation uses python-flint and
the exact endpoint caps exported by Stage B. The 49 rational nodes are
obtained by Newton iteration. Run verify_lower from the independent verifier
on the resulting JSON to check existence, gluing and energy bounds.
"""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DENOMINATOR = 10**9


def stage_b_caps(scan):
    records = [json.loads(line) for line in scan.read_text(encoding="utf-8").splitlines()]
    if len(records) != 48:
        raise ValueError("expected 48 Stage B cells")
    caps = []
    for i, row in enumerate(records):
        left = 3 + Fraction(i, 16)
        if (Fraction(row["left"]), Fraction(row["right"])) != (left, left + Fraction(1, 16)):
            raise ValueError(f"Stage B cell {i} has incorrect coverage")
        if not all(type(v) is str for v in row["caps_scaled"]):
            raise ValueError("expected rational strings for the Stage B caps")
        a, b = (Fraction(v)*100000 for v in row["caps_scaled"])
        if a.denominator != 1 or b.denominator != 1 or (caps and a != caps[-1]):
            raise ValueError(f"Stage B cell {i} has incompatible caps")
        if not caps:
            caps.append(int(a))
        caps.append(int(b))
    return caps


def field(state, theta):
    """Direct transcription of four times the six scaled right-hand sides."""
    x, y, z, a, b, c = state
    return (
        3*(y*z-b*c) - 8*x + 4*theta,
        7*(x*z-a*c) - 8*y + 8*theta,
        -10*(x*y-a*b) - 24*z,
        5*(y*c-b*z) - 4*a,
        5*(x*c-a*z) - 4*b,
        2*(a*y-x*b) - 12*c,
    )


def nodes():
    from flint import fmpq, fmpq_mat

    state = list(map(fmpq, (1, 2, 0, 1, 1, 0)))
    state[3] = fmpq(3, 2)
    state[5] = fmpq(1, 3)
    result = []
    for i in range(49):
        theta = 3 + fmpq(i, 16)
        for _ in range(12):
            value = field(state, theta)
            columns = []
            for j in range(6):
                trial = state.copy()
                trial[j] += 1
                # Multiaffinity makes this unit forward difference exact.
                columns.append([u-v for u, v in zip(field(trial, theta), value)])
            jac = fmpq_mat([list(row) for row in zip(*columns)])
            delta = jac.solve(fmpq_mat([[v] for v in value]))
            nums = [int(round((v - delta[j, 0])*DENOMINATOR)) for j, v in enumerate(state)]
            updated = [fmpq(n, DENOMINATOR) for n in nums]
            if updated == state:
                break
            state = updated
        else:
            raise RuntimeError(f"rounded Newton iteration failed at theta={theta}")
        result.append(nums)
    return result


def encode(caps, node_rows):
    # One line per node, with LF newlines on all platforms.
    node_text = ",\n".join("    " + json.dumps(row) for row in node_rows)
    return ('{\n  "schema": "p16.magnetic-equilibrium.secants.v1",\n'
            f'  "node_denominator": {DENOMINATOR},\n'
            f'  "cap_numerators": {json.dumps(caps)},\n'
            f'  "nodes": [\n{node_text}\n  ]\n}}\n').encode("ascii")


def main():
    path = ROOT / "certificates" / "lower.json"
    payload = encode(stage_b_caps(ROOT / "src" / "parameter_scan.jsonl"), nodes())
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_bytes(payload)
        staged.replace(path)
    print("sha256", sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
