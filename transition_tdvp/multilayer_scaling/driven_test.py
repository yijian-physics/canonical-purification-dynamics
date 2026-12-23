"""Full-spin verification without sector truncation or solver calls."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from ..adaptive_local_lift.solver import start
from ..cmi_loss_lift.s120 import reduced
from ..dynamical_markov.reference import TC, entropy
from ..interacting_scaling.physical.direct import segment
from .driven import LOSS_RADIUS, ROOT_RADIUS, WIDTHS, Observer


def full_spectrum(a):
    # Detect exactly zero rows directly, without knowing the reachable sector.
    occupied = np.flatnonzero(np.any(a != 0, axis=0) | np.any(a != 0, axis=1))
    ix = np.ix_(occupied, occupied)
    b = a[ix]
    e, u = eigh((b + b.conj().T) / 2, driver="evr")
    assert min(e) > -1e-11
    p = e[e > 0]
    root = np.zeros_like(a)
    root[ix] = (u * np.sqrt(e.clip(min=0))) @ u.conj().T
    return root, -float(p @ np.log(p))


def conditional_information(a, h, n, j):
    """Four-term physical I(S:E|B), with no cancellation assumptions."""
    s = {j, j + 2}
    complement = entropy(reduced(a, n, sorted(set(range(n)) - s)))
    values = {}
    for w in WIDTHS:
        left = start(n, j, 3, w)
        window = set(range(left, left + w))
        assert s <= window
        h_w = entropy(reduced(a, n, sorted(window)))
        h_b = entropy(reduced(a, n, sorted(window - s)))
        values[w] = h_w + complement - h_b - h
    return values


def phase_factors(n):
    phase = np.array([1.0 + 0.0j])
    for j in range(n):
        phase = np.kron(
            phase, np.ones(2) if j % 2 else np.exp(-1j * np.pi / 8 * np.array([1.0, -1.0]))
        )
    return phase


def full_map(a, n, j, q):
    # Reverse the two ket and the two corresponding bra axes.
    axes = (j, j + 2, j + n, j + 2 + n)
    b = np.flip(a.reshape((2,) * (2 * n)), axis=axes).reshape(a.shape)
    return (1 - q) * a + q * b


def check_case(n, v, t):
    q = 0.5 if t == TC else float(-np.expm1(-t))
    r = Observer(n, v, t)
    phase = phase_factors(n)
    maxima = {}

    def record(key, number, bound):
        x = abs(float(number))
        assert x <= bound, (n, v, t, key, x, bound)
        maxima[key] = max(maxima.get(key, 0.0), x)

    def compare(a, x):
        gap = a.copy()
        gap[r.ix] -= r.rho
        record("density", np.linalg.norm(gap), 1e-11)
        gap[r.ix] = 0.0
        record("outside_even", np.linalg.norm(gap), 1e-13)
        gap = x.copy()
        gap[r.ix] -= r.root
        record("principal_root", np.linalg.norm(gap), ROOT_RADIUS)

    a = np.zeros((1 << n, 1 << n), complex)
    a[0, 0] = 1.0
    a = segment(a, v, t)
    x, h = full_spectrum(a)
    compare(a, x)
    rotation = []
    events = [*r.js, None, *r.js]
    for j in events:
        if j is None:
            b = phase[:, None] * a * phase.conj()
            out = r.rotate()
        else:
            b = full_map(a, n, j, q)
            out = r.step(j, q)
        y, k = full_spectrum(b)
        compare(b, y)
        record("state_change", np.linalg.norm(b - a) - out["change"], 1e-11)
        for pos in r.js if j is None else (j,):
            before = conditional_information(a, h, n, pos)
            after = conditional_information(b, k, n, pos)
            for w in WIDTHS:
                loss = before[w] - after[w]
                if j is None:
                    record("rotation_cmi", loss, LOSS_RADIUS)
                    record("rotation_gain", out[f"L{w}"], LOSS_RADIUS)
                else:
                    record("loss", loss - out[f"L{w}"], out[f"e{w}"])
        if j is None:
            record(
                "root_covariance",
                np.linalg.norm(y - phase[:, None] * x * phase.conj()),
                ROOT_RADIUS,
            )
            rotation.append(out["change"])
        elif len(rotation) == 1:
            rotation.append(out["change"])
        a, x, h = b, y, k
    assert min(rotation) > 1e-10 and len(rotation) == 2
    # Signed, unnormalised probes include a vector in the parity complement.
    for i, j, c in ((0, 0, -0.85), (1, 0, 1.2j)):
        y = [np.eye(4, dtype=complex)[0].reshape(1, 4, 1) for _ in range(n)]
        y[-1] = c * np.eye(4)[2 * i + j].reshape(1, 4, 1)
        z = -x.copy()
        z[i, j] += c
        raw, radius = r.score(y)
        record("score", raw - np.linalg.norm(z), radius)
    return {
        "n": n,
        "v": v,
        "t": t,
        "q": q,
        "events": len(events),
        "max_abs": maxima,
        "rotation_change": rotation[0],
        "next_map_change": rotation[1],
    }


def main():
    assert __debug__ and all(
        os.environ[k] == "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
        )
    )
    out = Path(os.environ.get("STUDY_OUT", Path(__file__).parent))
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for n in (9, 11):
        for v in (0.5, 0.0):
            for t in (0.01, TC):
                row = check_case(n, v, t)
                rows.append(row)
                print(json.dumps(row), flush=True)
    data = {"root_radius": ROOT_RADIUS, "loss_radius": LOSS_RADIUS, "cases": rows}
    (out / "driven_checks.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
