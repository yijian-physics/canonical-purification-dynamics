"""Small-ring gauge and locality controls without any spatial truncation."""

import argparse
from itertools import chain

import numpy as np

from .locality import (
    OUT,
    RATES,
    arranged,
    controlled,
    event,
    layout,
    optimal,
    original,
    parity,
    population,
    references,
    write,
)


def trajectory(n, alpha, prep, radii, dt=0.25, horizon=8.0):
    marks = sorted(
        {
            t
            for t in (0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, horizon)
            if t <= horizon
        }
    )
    times = [0.0]
    for mark in marks:
        while times[-1] < mark:
            times.append(min(mark, times[-1] + dt))
    exact = iter(references(n, alpha, prep, times))
    p = population(n, prep)
    names = ("optimal", "conditional", "procrustes", "conditional_feedback")
    states = {(r, m): np.sqrt(p) for r in radii for m in names}
    intrinsic = dict.fromkeys(states, 0.0)
    largest = intrinsic.copy()

    def observe(t):
        target, split = np.sqrt(next(exact)), np.sqrt(p)
        splitting = np.linalg.norm(target - split)
        for (r, m), z in states.items():
            yield dict(
                n=n,
                alpha=alpha,
                prep=prep,
                buffer=r,
                method=m,
                dt=dt,
                t=t,
                signed=np.linalg.norm(z - target),
                signed_split=np.linalg.norm(z - split),
                absolute_split=np.linalg.norm(abs(z) - split),
                sign_drift=2 * np.linalg.norm(np.minimum(z, 0)),
                even_mass=z[~parity(n)] @ z[~parity(n)],
                splitting=splitting,
                largest_single=largest[r, m],
                sum_single=intrinsic[r, m],
            )

    yield from observe(0.0)
    for t, end in zip(times, times[1:]):
        h = (end - t) / 2
        k = event(alpha, h)
        for c in chain(range(n), reversed(range(n))):
            v0, _ = arranged(p, n, c, 0)
            no0 = (k @ v0.reshape(8, -1)).reshape(v0.shape)

            def global_order(a, r):
                return (
                    a.reshape((2,) * n)
                    .transpose(np.argsort(layout(n, c, r)[0]))
                    .ravel()
                )

            nxt = global_order(no0, 0)
            for r in radii:
                v, edge = arranged(p, n, c, r)
                no, _ = arranged(nxt, n, c, r)
                x, y = np.sqrt(v), np.sqrt(no)
                a, b = x.reshape(8 * 4**r, -1), y.reshape(8 * 4**r, -1)
                for m in names:
                    z = arranged(states[r, m], n, c, r)[0]
                    if m == "conditional_feedback":
                        u = np.abs(z)
                        un = np.sqrt(
                            np.maximum(0, (k @ (z * z).reshape(8, -1)).reshape(z.shape))
                        )
                        res = controlled(u, un, z)
                        local = float(np.linalg.norm(controlled(u, un) - un))
                    elif m == "conditional":
                        res = controlled(x, y, z)
                        local = float(np.linalg.norm(controlled(x, y) - y))
                    else:
                        width = a.shape[1]
                        zz = np.column_stack([a, z.reshape(a.shape)])
                        if m == "optimal":
                            # The global parity selection rule makes the cross-Gramian
                            # block-diagonal. Complete the optimal action in each block.
                            val = np.empty_like(zz)
                            for q in (0, 1):
                                mask = parity(3 + 2 * r) == q
                                val[mask] = optimal(a[mask], b[mask], zz[mask])
                        else:
                            val = original(a, b, edge, zz)
                        local = float(np.linalg.norm(val[:, :width] - b))
                        res = val[:, width:].reshape(z.shape)
                    states[r, m] = global_order(res, r)
                    largest[r, m] = max(largest[r, m], local)
                    intrinsic[r, m] += local
            p = nxt
        yield from observe(end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("--rates", nargs="+", type=float, default=RATES)
    parser.add_argument("--radii", nargs="+", type=int)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--horizon", type=float, default=8.0)
    args = parser.parse_args()
    widths = (
        args.radii if args.radii is not None else tuple(range((args.n - 3) // 2 + 1))
    )
    path = OUT / f"locality_oracle_n{args.n}_t{args.horizon:g}_dt{args.dt:g}.csv.gz"
    rows = (
        row
        for alpha in args.rates
        for prep in ("uniform", "pairs")
        for row in trajectory(args.n, alpha, prep, widths, args.dt, args.horizon)
    )
    write(path, rows)
    print("Wrote", path, flush=True)
