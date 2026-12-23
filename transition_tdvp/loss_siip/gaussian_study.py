"""Physical Gaussian inputs, independent observers and supported-lift controls."""

import csv
from pathlib import Path
from time import perf_counter
import numpy as np

from ..cmi_loss_lift import gaussian as lift
from .gaussian import Adapter, frame
from .integrate import Controls, evolve

OUT = Path(__file__).with_name("results")


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / (name+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def gain(n):
    d = np.eye(n)[:-1]+np.eye(n, k=1)[:-1]
    return d.T @ d


def pair(n):
    """Hole covariance. Couple the normalized first jump to the far site."""
    q = np.eye(n)*.5
    q[-1, :2] = q[:2, -1] = -.45/np.sqrt(2.)
    return q


def supplied(n, prep, t):
    """Build a signed-angle chart once. The positive opening is first order."""
    g = gain(n)
    if prep == "vacuum":
        a, u = np.linalg.eigh(g)
        x = (u*np.sqrt(t*np.maximum(a, 0.))) @ u.T
    else:
        q = pair(n) if prep == "pair" else lift.thermal(n, t)
        a, u = np.linalg.eigh(q)
        x = (u*np.arccos(np.sqrt(a.clip(0., 1.)))) @ u.T
    return Adapter(x, g)


def reference(n, prep, t):
    if prep != "pair":
        return lift.frame(lift.thermal(n, t))
    # The exact semigroup acts on the holes. Only the observer uses this.
    d = lift.thermal(n, t/2)
    return lift.frame(d @ pair(n) @ d)


def benchmark(n, prep, t0, cfg):
    tick = perf_counter()
    model = supplied(n, prep, t0)
    setup = perf_counter()-tick
    times = [t0] + list((0. if prep == "vacuum" else t0)+np.arange(1, 5)/8)
    states, stats = evolve(model, times, cfg)
    stats["setup"] += setup
    tick = perf_counter()
    rows = []
    initial = reference(n, prep, 0. if prep == "vacuum" else t0)
    for t, x in states:
        exact = reference(n, prep, t)
        rows.append(dict(t=t, error=lift.signed_error(frame(x), exact),
                         motion=lift.signed_error(initial, exact)))
    stats["observer"] = perf_counter()-tick
    return rows, stats


def local_control(n, prep, start=0., width=24, dt=.125, duration=.5):
    """Replay only the determinant fit, then score. Time includes cache setup."""
    q0 = pair(n) if prep == "pair" else lift.thermal(n, start)
    x = lift.frame(q0)
    tick = perf_counter()
    local = lift.Local(n, start, width)
    if prep == "pair":
        for lo, q in local.cache.regions.values():
            q[:] = q0[lo:lo+len(q), lo:lo+len(q)]
    states = []
    for k in range(1, round(duration/dt)+1):
        for jump, fraction in local.events:
            left, u, _ = local.gate(jump, dt*fraction)
            lift.rotate(x, left, u)
        states.append((start+k*dt, x.copy()))
    secs = perf_counter()-tick
    errors = [lift.signed_error(y, reference(n, prep, t)) for t, y in states]
    # The previous study fitted this same schedule. Its gate() also computes
    # a frame-to-frame comparator, with no propagation of that comparator here.
    first = lift.forward(q0, 0, dt/2)
    cmi, loss = lift.info(q0, first, 0, 0, width)
    a, b = lift.frame(q0), lift.frame(first)
    lower = abs(a[n-1] @ a[-1] - b[n-1] @ b[-1])
    return dict(n=n, prep=prep, t0=start, width=width, dt=dt,
                first_cmi=cmi, first_loss=loss, first_lower=lower, peak=max(errors),
                end=errors[-1], seconds=secs, gates=len(states)*len(local.events))


def run():
    cases = [("thermal", 4.), ("thermal", 1.), ("thermal", .125),
             ("vacuum", 0.), ("pair", 0.)]
    rows = [local_control(n, prep, start) for prep, start in cases
            for n in (64, 128, 256)]
    save("gaussian_lifts", rows)


if __name__ == "__main__":
    run()
