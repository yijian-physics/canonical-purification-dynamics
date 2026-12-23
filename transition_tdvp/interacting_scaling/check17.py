"""Independent signed-root enclosure tests on the split lift using scaled Pauli coefficients."""

import sys, time, json, gzip, threading
import numpy as np
from .harness import HERE, direct, make, drive, m
from .ranked.witness import square, site, ref
from .ranked.probe import product
from .ranked.weighted import estimate
from .physical.pauli import Train
from time import perf_counter as tick


def check(y, q, k):
    w = product(y)
    o = [site.left(z) for z in w]
    Y = square(y)
    r = ref.chain_distance([a @ b for a, b in zip(o, q.A)], [a @ b for a, b in zip(o, Y)])
    b, c, d = estimate(y, k)
    return [float(x) for x in (r, b, c, d, (r * d + c * q.error) / max(1 - b, 1.0e-12))]


def test(n, v, k, cap):
    ctl = make(n, "new", json.loads((HERE / "policies.json").read_text())["new"])
    q = Train(n, 1e-10, cap)
    for op in direct.initialize(n, True):
        drive(ctl, op)
    start = tick()
    for j, (t, h, c) in enumerate(direct.grid(direct.TIMES, 0.025)):
        for i, op in enumerate(direct.schedule(n, v, h, True)):
            drive(ctl, op)
            q.step(op)
            if op.kind == "mix" and op.j == n - 2 or op.kind == "znoise" and op.j == n - 1:
                a = tick()
                out = check(ctl.y.tensors, q, k)
                print(
                    j,
                    round(t, 5),
                    i,
                    ctl.a.bond_dimension(),
                    f"{q.error:.2g}",
                    *[round(x, 6) for x in out],
                    round(tick() - a, 3),
                    round(tick() - start, 2),
                    flush=True,
                )
        if tick() - start > 370:
            break


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    test(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
