"""Independent physical-basis Taylor, spectral and entropy checks. No solver calls."""

import csv
import math

import numpy as np
from scipy.linalg import eigh, eigvalsh
from scipy.special import xlogy

from ..dynamical_markov.model import spin, X
from ..dynamical_markov.reference import root
from ..interacting_scaling.physical.direct import segment
from .physical import HERE, initialize, load_input, matrix, read, trajectory, write

FILE = HERE / "independent.json"
PANELS = {"a": (0.0, 0.01), "b": (0.0, math.log(2)), "c": (0.5, 0.01), "d": (0.5, math.log(2))}
POSITIONS = [0, 2, 4, 6]
SITES = set(range(9))
norm = np.linalg.norm


def entropy(rho, keep):
    """Trace repeated bra/ket site indices, using ascending physical site order."""
    rows = list(range(9))
    cols = [9 + i if i in keep else i for i in rows]
    r = np.einsum(rho.reshape([2] * 18), rows + cols)
    d = 1 << len(keep)
    r = r.reshape(d, d)
    values = eigvalsh((r + r.conj().T) / 2, driver="evd")
    assert values.min() > -1e-11 and abs(values.sum() - 1) < 1e-11
    values = values[values > 0.0]
    return -float(xlogy(values, values).sum())


def spectrum(rho):
    """Use all 512 physical coordinates including the numerical null space."""
    assert norm(rho - rho.conj().T) < 1e-11 and abs(np.trace(rho) - 1) < 1e-11
    vals, U = eigh((rho + rho.conj().T) / 2, driver="evd")
    assert vals[0] > -1e-11
    vals = np.maximum(vals, 0.0)
    y = (U * np.sqrt(vals)) @ U.conj().T
    assert norm(y @ y - rho) < 1e-11
    return y, -float(xlogy(vals, vals).sum())


def compare(archived, fields, values):
    return max(abs(float(archived[key]) - value) for key, value in zip(fields, values))


def measure(label, archived, geometry):
    v, t = PANELS[label]
    p = 0.5 if t == math.log(2) else -math.expm1(-t)
    vacuum = np.zeros((512, 512), complex)
    vacuum[0, 0] = 1
    rho = segment(vacuum, v, t)
    refs = list(trajectory(label))
    y, H = spectrum(rho)
    inputs = norm(matrix(load_input(label)) - y)
    density = [norm(rho - refs[0])]
    signed = [norm(y - root(refs[0]))]
    errors = []
    csv_errors = []
    gain_errors = []
    for k, j in enumerate(POSITIONS, 1):
        op = spin(9, {j: X, j + 2: X})
        new = (1 - p) * rho + p * (op @ rho @ op.getH())
        z, h = spectrum(new)
        density.append(norm(new - refs[k]))
        signed.append(norm(z - root(refs[k])))
        S = {j, j + 2}
        env = SITES - S
        env0, env1 = entropy(rho, env), entropy(new, env)
        assert abs(env1 - env0) < 1e-11
        for w in range(3, 7):
            left = min(max(0, j - ((w - 3) // 2)), 9 - w)
            W = set(range(left, left + w))
            g = geometry[k - 1][str(w)]
            assert (g["left"], g["width"]) == (left, w)
            i, f = entropy(rho, W), entropy(new, W)
            before = i + env0 - entropy(rho, W - S) - H
            after = f + env1 - entropy(new, W - S) - h
            loss = before - after
            gain = h - H - f + i
            errors.append(
                compare(g, ("before", "after", "loss", "gain"), (before, after, loss, gain))
            )
            gain_errors.append(abs(loss - gain))
            if w in (4, 6):
                r = archived[v, t, j, w]
                assert int(r["left"]) == left and abs(float(r["p"]) - p) < 1e-14
                csv_errors.append(compare(r, ("ci", "co", "loss"), (before, after, loss)))
        rho, H = new, h
    assert len(signed) == 5 and len(errors) == 16 and len(csv_errors) == 8
    assert max(density) < 1e-11 and max(inputs, *signed) < 2e-6
    assert max(*errors, *gain_errors, *csv_errors) < 1e-10
    return dict(
        V=v,
        t=t,
        p=p,
        root_input=inputs,
        density_gaps=density,
        root_gaps=signed,
        cmi_windows=len(errors),
        archive_windows=len(csv_errors),
        geometry_max=max(errors),
        archive_max=max(csv_errors),
        entropy_identity_max=max(gain_errors),
    )


def run():
    assert __debug__
    with (HERE.parent / "interacting_scaling/probes/baths.csv").open() as f:
        archived = {
            (float(r["V"]), float(r["t"]), int(r["j"]), int(r["w"])): r
            for r in csv.DictReader(f)
            if int(r["n"]) == 9
        }
    geometry = read(HERE / "geometry.json")
    result = {}
    for label in PANELS:
        q = measure(label, archived, geometry[label])
        print(
            label,
            "max root discrepancy",
            max(q["root_input"], *q["root_gaps"]),
            "CMI discrepancy",
            q["geometry_max"],
            flush=True,
        )
        result[label] = q
    if not FILE.exists():
        write(FILE, result)
    else:
        old = read(FILE)
        assert old.keys() == result.keys()
        for panel, q in result.items():
            assert old[panel].keys() == q.keys()
            for k, x in q.items():
                # Alternate implementations of the eigensolver may differ in the null space.
                tol = 2e-6 if k in ("root_gaps", "root_input") else 1e-10
                np.testing.assert_allclose(x, old[panel][k], atol=tol, rtol=0)


if __name__ == "__main__":
    initialize()
    run()
