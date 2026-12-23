"""Post-processing only. Independent enclosure against physical and split densities."""

import numpy as np
from ..ranked.weighted import vector
from ..ranked.witness import site, ref, square, truncate, snap, refresh
from ..ranked.probe import product
from ..ranked.bound import group
from ..harness import HERE, direct, now, json, sys, gzip, threading, m, drive, make, time
from ..physical.pauli import Train
from ..pilot import P
from functools import reduce
from operator import matmul
from math import prod


def inner(a, b):
    e = np.ones((1, 1))
    for x, y in zip(a, b):
        t = e @ y.reshape(len(y), -1)
        e = x.reshape(-1, x.shape[2]).conj().T @ t.reshape(-1, y.shape[2])
    return e.item().real


def radius(y, weights):
    data = []
    for k in weights:
        blocks = []
        position = 0
        for n in k:
            blocks.extend(group(y[position : position + n], n))
            position += n
        assert position == len(y)
        c = 1.0 + 0j
        coeff = 1.0
        u = 1.0
        h = np.ones(1)
        i = 0
        for n, z in zip(k, vector(blocks)):
            p = z[0, :, :, 0]
            phase = np.trace(p)
            phase /= abs(phase)
            p = p * phase.conjugate()
            c *= phase
            assert np.linalg.norm(p - p.conj().T) < 1e-9 and np.linalg.eigvalsh(p)[0] > 0
            inv = np.linalg.inv((p + p.conj().T) * 0.5)
            f = inv / np.sqrt(len(inv))
            weighted = inv @ z.transpose(0, 3, 1, 2)
            h = h @ np.linalg.svd(weighted, compute_uv=False)[:, :, 0]
            u *= np.linalg.norm(f, 2)
            data.append((i, n, f))
            i += n
        return float(h[0] - 1 + abs(1 - c) + 1.0e-8), u, data


def evaluate(y, refs, cost, variant=None):
    w = product(y)
    ops = [site.left(b) for b in w]
    un = [np.linalg.inv(b) for b in w]
    yy = [a @ b for a, b in zip(ops, square(y))]
    m0 = inner(yy, yy)
    distances = []
    for rho, e in refs:
        x = [a @ b for a, b in zip(ops, rho)]
        d2 = inner(x, x) + m0 - 2 * inner(x, yy)
        assert d2 > -1e-10
        distances.append(np.sqrt(max(0.0, d2) + 1e-12))
    result = []
    for k in variant or [[4, 4, 4, 5], [5, 4, 4, 4], [6, 5, 6]]:
        b, c, data = radius(y, [k])
        d = prod(np.linalg.norm(f @ reduce(np.kron, un[i : i + n]), 2) for i, n, f in data)
        scores = [
            (r * d + c * (e + 2.0e-9)) / max(1 - b, 1.0e-14) + cost + 2e-6
            for r, (_, e) in zip(distances, refs)
        ]
        result.append(dict(w=k, gap=b, scale=d, lip=c, dist=distances, cost=cost, upper=scores))
        if max(scores) < 0.00999:
            break
    return min(result, key=lambda r: max(r["upper"]))


def compress(ctl, cap):
    b, err = truncate(ctl.a.tensors, 1.0e-7, cap)
    return [P @ v for v in b], err


def pilot():
    ctl = make(17, "new", json.loads((HERE / "policies.json").read_text())["new"])
    q = Train(17, 1e-10, 48)
    for op in direct.initialize(17, True):
        drive(ctl, op)
    start = now()
    for j, (t, h, c) in enumerate(direct.grid(direct.TIMES, 0.025)):
        for i, op in enumerate(direct.schedule(17, 0.5, h, True)):
            drive(ctl, op)
            q.step(op)
            if j not in (8, 12, 14, 16, 18, 20, 22, 24, 28, 32, 40, 56) or i != 30:
                continue
            for cap in [6, 8, 12]:
                a = now()
                z, e = compress(ctl, cap)
                r = evaluate(z, [(q.A, q.error)], e)
                print(
                    j,
                    round(t, 4),
                    i,
                    cap,
                    round(e, 6),
                    round(q.error, 7),
                    r["w"],
                    *[
                        round(v, 6)
                        for v in (
                            r["gap"],
                            r["scale"],
                            r["dist"][0],
                            r["upper"][0],
                            now() - a,
                            now() - start,
                        )
                    ],
                    flush=True,
                )
        if now() - start > 290:
            break


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    pilot()
