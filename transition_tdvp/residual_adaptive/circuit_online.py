"""Replay saved bath inputs. Compare causal fits with independent positive-root oracles.

This module runs separately from the online solver and never selects its gates.
"""

import csv
from unittest.mock import patch
import numpy as np
from . import engine
from .circuit import norm, optimum
from .circuit_probe import DATA, unfold
from ..adaptive_bond_scaling.design import WORK, roots, design, path
from ..multilayer_scaling.worker import load
from ..multilayer_scaling.driven import matrix


def physical(case, n, event):
    w = np.arange(1 << (n - 1))
    even = np.sort(w ^ (w << 1))
    y = np.zeros((1 << n, 1 << n), complex)
    y[np.ix_(even, even)] = np.load(roots(case) / f"{event}.npy")
    return y


def checkpoint(source, i):
    with np.load(source / f"{i}.npz") as f:
        return (f["a"], f["b"]), (f["defect"], f["scale"])


def replay(solver, state, e, i, out):
    """Observe target and last pre-compression state without modifying calculations."""
    inputs = []
    fits = []
    split = engine.schmidt
    lift = engine.lift

    def inspect_split(x, *args):
        inputs.append(x)
        return split(x, *args)

    def inspect_fit(x, target, *args):
        z, m = lift(x, target, *args)
        fits.append((target, z))
        return z, m

    with patch.object(engine, "schmidt", inspect_split), patch.object(engine, "lift", inspect_fit):
        answer, m = solver.update(state, e, i)
    assert "substep" not in m and not m["attempts"]
    n = solver.n
    x = engine.unpack(state[0], n)
    y = engine.unpack(answer[0], n)
    pre = inputs[-1] if inputs else x
    moves = [r for r in m["it"] if "width" in r]
    assert len(moves) == len(fits)
    good = [(r, t, z) for r, (t, z) in zip(moves, fits) if r.get("accepted")]
    assert len(good) == m["depth"]
    if good:
        r, t, z = good[-1]
        assert norm(z - pre) < 1.0e-11 and abs(norm(t - z) - r["fit"]) < 1.0e-11
        left = min(g["left"] for g, _, _ in good)
        w = max(g["left"] + g["width"] for g, _, _ in good) - left
        assert w == m["width"]
        floor = optimum(*[unfold(engine.pauli(v, n), left, w) for v in (x, out)])
        assert floor <= norm(pre - out) + 1.0e-8
    else:
        left = w = 0
        floor = norm(x - out)
        assert norm(x - pre) < 1.0e-11
    assert abs(norm(pre - y) - m["compression"]) < 1.0e-10
    return y, dict(
        left=left,
        width=w,
        full_chain=int(w == n),
        depth=len(good),
        chi=m["chi"],
        reason=m["reason"],
        optimum=floor,
        pre=norm(pre - out),
        post=norm(y - out),
        compression=norm(pre - y),
        last_fit=good[-1][0]["fit"] if good else "",
        last_prediction_error=norm(good[-1][1] - out) if good else "",
        peak_gate_defect=max([g["unitarity"] for g, _, _ in good] or [0.0]),
    )


def probe(case):
    n, v, p, events = design(case, 75)
    source = WORK / "block" / f"{case}-75-lift-full-1"
    solver = engine.Solver(matrix(load(path(case))), "lift", len(events))
    for i in (1, 2, 3, 23, 24):
        e = events[i - 1]
        assert e["event"] == i and e["op"] == "bath"
        before = physical(case, n, i - 1)
        out = physical(case, n, i)
        exact = engine.schmidt(before, n, 0.0)[0], engine.pack_defect(np.zeros_like(before))
        for name, state in (("exact", exact), ("online", checkpoint(source, i - 1))):
            y, record = replay(solver, state, e, i, out)
            diff = norm(y - engine.unpack(checkpoint(source, i)[0], n)) if name == "online" else 0.0
            assert diff < 1.0e-9, (case, i, diff)
            yield dict(
                case=case,
                n=n,
                v=v,
                p=p,
                layer=e["layer"],
                event=i,
                j=e["j"],
                incoming=name,
                in_error=norm(engine.unpack(state[0], n) - before),
                **record,
                replay_gap=diff,
            )


def main():
    rows = [r for case in ("9bhalf", "9dhalf") for r in probe(case)]
    with (DATA / "circuit_online.csv").open("w") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print("Checked", len(rows), "online and exact-input fits")


if __name__ == "__main__":
    main()
