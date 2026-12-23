"""SWSSB gate losses along exact split prefixes and connected, blind lifts."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import kl_div

from ..swssb_unconditioned.lift import clock, cycle, rotations
from ..swssb_unconditioned.reference import initial, populations
from ..swssb_unconditioned.study import write

OUT = Path(__file__).with_name("results")


def _table(full, center, n, r):
    a = cycle(full, center - 1 - r, n).reshape(1 << r, 8, 1 << r, -1)
    return a.transpose(0, 2, 1, 3).reshape(4**r, 8, -1)


def _words(table, center, n, r):
    a = table.reshape(1 << r, 1 << r, 8, -1).transpose(0, 2, 1, 3)
    return cycle(a, 1 + r - center, n)


def _marginal(table, r):
    return table.sum(axis=2).reshape(1 << r, 1 << r, 8).transpose(0, 2, 1)


def _kl(x, y):
    """Sum generalized KL terms with a stable series near x=y."""
    diff = x - y
    z = np.divide(diff, y, out=np.zeros_like(diff), where=y > 0)
    # (1+z) log(1+z) - z = z²/2 - z³/6 + z⁴/12 - z⁵/20 + ...
    approx = diff * z * (0.5 + z * (-1/6 + z * (1/12 - z/20)))
    return float(np.where((abs(z) < 1e-3) & (y > 0), approx, kl_div(x, y)).sum())


def information(p, q, kernel):
    """CMI and loss in nats, using positive conditional relative entropies.

    Input and output have axes (buffer, triple, entire exterior). Evaluate
    loss via the joint path law, avoiding subtraction of two large CMIs.
    """
    ps, qy = p.sum(axis=2, keepdims=True), q.sum(axis=2, keepdims=True)
    pe = p.sum(axis=1, keepdims=True)
    pb = pe.sum(axis=2, keepdims=True)
    target = ps * np.divide(pe, pb, out=np.zeros_like(pe), where=pb > 0)
    cmi = float(kl_div(p, target).sum())
    # Sum P(b,s) K(y|s) KL(P(e|b,s) || Q(e|b,y)) over nonzero edges.
    cond = np.divide(q, qy, out=np.zeros_like(q), where=qy > 0)
    y, s = np.nonzero(kernel)
    weight = kernel[y, s][:, None, None]
    a, b = p.transpose(1, 0, 2)[s], cond.transpose(1, 0, 2)[y]
    return cmi, _kl(weight * a, (weight * ps.transpose(1, 0, 2)[s]) * b)


def advance(x, method, kernel, r):
    """The practical gate receives only its own squared window marginal."""
    gate = rotations(_marginal(x*x, r), kernel, r, r, method)
    return gate @ x, gate


def trace(n, alpha, r, dt, horizon, prep="seeded", refs=None):
    """Evolve two signed states and a separate unsampled observer."""
    if r < 0 or 3 + 2*r > n or dt <= 0 or not np.isclose(round(horizon / dt)*dt, horizon):
        raise ValueError("invalid window or time mesh")
    kernel = clock(alpha, dt/2)
    start = initial(n, prep)
    split = start.copy()
    root = np.sqrt(start)
    plane, polar = root.copy(), root.copy()
    times = np.arange(1, round(horizon / dt) + 1) * dt
    if refs is None:
        refs = populations(n, alpha, times, prep)
    gates, endpoints = [], []
    for end, ref in zip(times, refs):
        for j in (*range(n), *reversed(range(n))):
            x1, o1 = advance(_table(plane, j, n, r), "plane", kernel, r)
            x2, o2 = advance(_table(polar, j, n, r), "polar", kernel, r)
            plane = _words(x1, j, n, r)
            polar = _words(x2, j, n, r)

            # Diagnostics below have no feedback into the gate choices.
            p = _table(split, j, n, r)
            q = kernel @ p
            cmi, loss = information(p, q, kernel)
            u, v = np.sqrt(p), np.sqrt(q)
            g = rotations(_marginal(p, r), kernel, r, r, "polar")
            gates.append(dict(
                gate=len(gates) + 1, interval_end=end, center=j, cmi=cmi, loss=loss,
                gate_motion=np.linalg.norm(u - v),
                polar_exact_fit=np.linalg.norm(g @ u - v),
                polar_fit_change=np.linalg.norm((o2 - g) @ u),
                polar_defect=np.linalg.norm(o2 @ u - v),
                plane_defect=np.linalg.norm(o1 @ u - v),
                polar_split=np.linalg.norm(x2 - v), plane_split=np.linalg.norm(x1 - v)))
            split = _words(q, j, n, r)
        target = np.sqrt(ref)
        endpoints.append(dict(t=end, gates=len(gates), motion=np.linalg.norm(root - target),
                              split_ct=np.linalg.norm(np.sqrt(split) - target),
                              polar_ct=np.linalg.norm(polar - target),
                              plane_ct=np.linalg.norm(plane - target)))
    return gates, endpoints


def summarize(gates, endpoints, horizon):
    prefix = [v for v in gates if v["interval_end"] <= horizon]
    ends = [v for v in endpoints if v["t"] <= horizon]
    loss = np.array([v["loss"] for v in prefix])
    peak = lambda rows, field: max(v[field] for v in rows)
    # Polar bound for exact-input fits with the implemented conditional floor.
    floor = np.log1p(8e-24)
    bound = (np.sqrt(2 * (loss + floor)) + np.sqrt(2 * floor)).sum()
    mismatch = sum(v["polar_fit_change"] for v in prefix)
    split = peak(ends, "split_ct")
    return dict(
        horizon=horizon, gates=len(prefix), cmi_min=min(v["cmi"] for v in prefix),
        cmi_max=peak(prefix, "cmi"), max_loss=loss.max(), total_loss=loss.sum(),
        exact_fit_sum_bound=bound, fit_change_sum=mismatch,
        ct_sum_bound=bound + mismatch + split,
        polar_defect_sum=sum(v["polar_defect"] for v in prefix),
        peak_motion=peak(ends, "motion"), peak_split_ct=split,
        peak_polar_split=peak(prefix, "polar_split"), peak_plane_split=peak(prefix, "plane_split"),
        peak_polar_ct=peak(ends, "polar_ct"), peak_plane_ct=peak(ends, "plane_ct"))



def jobs():
    # Symmetric sweeps. Avoid a one-site exterior except in unit tests.
    for n in (8, 10, 12, 14):
        for r in (1, 2, 3):
            if 3 + 2*r <= n - 3:
                yield n, 0.8, r, 0.25, 1, "seeded"
    for a in (0.05, 0.44, 0.65, 0.8, 0.95, 0.98, 1.0):
        for r in (0, 1, 2, 3, 4):
            if a in (0.05, 0.44, 0.98, 1.0) and r != 3:
                continue
            horizon = 8 if r == 3 and a in (0.8, 0.95) else 1
            yield 16, a, r, 0.25, horizon, "seeded"
    for prep in ("pair", "edges", 0.5):
        yield 16, 0.8, 3, 0.25, 1, prep
    for a in (0.8, 0.95):
        yield 16, a, 3, 0.125, 1, "seeded"


def run(dest=OUT):
    summaries, records, scores = [], [], []
    for case, (n, a, r, dt, horizon, prep) in enumerate(jobs()):
        gates, endpoints = trace(n, a, r, dt, horizon, prep)
        params = dict(case=case, n=n, alpha=a, radius=r, width=3+2*r, dt=dt,
                      prep="iid" if prep == 0.5 else prep)
        scores.extend(dict(case=case, **row) for row in endpoints)
        records.extend(dict(case=case, **row) for row in gates)
        for t in (0.5, 1, 2, 4, 8):
            if t <= horizon:
                row = summarize(gates, endpoints, t)
                summaries.append(dict(**params, **row))
        print(case, n, a, r, dt, prep, horizon, row["max_loss"], row["peak_polar_ct"],
              row["peak_plane_ct"], flush=True)
    write("swssb", summaries, dest)
    write("swssb_gates", records, dest)
    write("swssb_endpoints", scores, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
