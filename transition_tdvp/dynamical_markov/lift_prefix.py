"""Offline separation of support, fit-window and accumulated-input errors."""

from collections import defaultdict

import numpy as np
from ..cmi_loss_lift.s120 import reduced, unfold
from ..local_lift_comparison import core
from . import reference as ref
from .lift import reconstruct, strang
from .lift_observe import exact_op, positive
from .lift_run import OUT, save
from .lift_audit import validate


def optimum(a, b):
    """Best bounded-support unitary on the true incoming root."""
    # The polar optimization only needs the overlap on the union of row spans.
    first, second = np.hsplit(np.linalg.qr(np.hstack((a, b)), mode="r"), 2)
    u, _, vh = np.linalg.svd(second @ first.conj().T, full_matrices=False)
    return np.linalg.norm((u @ vh) @ first - second)


def history(n, V, w, r, rows, gates):
    logged = defaultdict(list)
    for g in gates:
        logged[g["phase"], g["step"]].append(g)
    start = 0.0
    spin = ref.rho(n, V, 0.0)
    for row in rows:
        t = row["t"]
        if not t:
            continue
        phase = row["phase"]
        if phase == "A":
            rho = spin
            ops = strang(n, V, t - start)
            start = t
        else:
            rho = ref.rho(n, V, t)
            ops = reconstruct(n, t)
        for op, event in zip(ops, logged[phase, row["step"]]):
            post = exact_op(rho, op)
            if op.kind == "mix":
                left, _, off, _ = core.geometry(n, op.j, op.width, w, r)
                assert event["left"] == left
                a = unfold(positive(rho)[0], n, left, w)
                b = unfold(positive(post)[0], n, left, w)
                interval = range(off, off + r)
                gate = core.fit(
                    reduced(rho, n, interval), reduced(post, n, interval), left - off, w
                )
                fresh = np.linalg.norm(gate.act(a[None])[0] - b)
                best = optimum(a, b)
                assert best <= min(fresh, event["local"]) + 1.0e-6
                yield dict(
                    n=n,
                    V=V,
                    phase=phase,
                    t=t,
                    i=int(event["i"]),
                    j=op.j,
                    loss=event["loss"],
                    best=best,
                    refitted=fresh,
                    implemented=event["local"],
                    endpoint=event["error"],
                )
            rho = post
        if phase == "A":
            spin = rho


def main():
    rows, gates = validate("primary")
    series = []
    for key, records in rows.items():
        if key[0] == 7 and key[2] == 4:
            series.extend(history(7, key[1], 4, 6, records, gates[key]))
    assert len(series) == 444
    save(OUT / "prefix_optimum.csv", series)


if __name__ == "__main__":
    main()
