"""One controller and one solver budget across all CMI-loss tests."""

from dataclasses import replace
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import matrix
from . import ring, spin
from .gaussian_study import benchmark, save
from .integrate import Controls, evolve
from ..swssb_unconditioned.reference import populations

SHARED = Controls(cap=8, iterations=64, rtol=1e-5, curvature=.003)
EXTENDED = replace(SHARED, iterations=48, reuse=False, max_cap=20)


class PolarizedOpening(spin.Adapter):
    """Use the existing positive Gram opening, then return to storage cap."""

    def initial(self):
        y, _ = self.open(.01, self.cap, 2*self.cap)
        return self.retract(y, self.cap)[0]


def spatial(model, n, prep, t0, end, cfg):
    if model == "SWSSB":
        adapter = ring.Adapter(n, .8, prep)
        times = np.arange(5)/4
    else:
        if prep == "quench":
            adapter = PolarizedOpening(n, "polarized", 0., cfg.cap)
            times = [.01, .02] + list(np.arange(1, 9)/8)
            prep = "polarized"
        else:
            adapter = spin.Adapter(n, prep, t0, cfg.cap)
            times = spin.checkpoints(t0, end)
    states, stats = evolve(adapter, times, cfg)
    tick = perf_counter()
    rows = []
    if model == "SWSSB":
        law = .5 if prep == "iid" else prep
        p = populations(n, .8, [t for t, _ in states], law)
        for (t, y), v in zip(states, p):
            x = np.sqrt(v)
            if t == 0.:
                initial = x
            rows.append(dict(t=t, error=np.linalg.norm(x-y.mps().dense()),
                             motion=np.linalg.norm(x-initial)))
    else:
        initial = spin.reference(n, prep, t0)
        for t, y in states:
            x = spin.reference(n, prep, t)
            rows.append(dict(t=t, error=np.linalg.norm(x-matrix(y)),
                             motion=np.linalg.norm(x-initial)))
    if len(rows) != len(states):
        raise ArithmeticError("incomplete observer")
    stats["observer"] = perf_counter()-tick
    return rows, stats


def measure(model, n, prep, t0, end, method, cfg):
    key = dict(model=model, n=n, prep=prep, start=t0, end=end, method=method)
    if model == "pump":
        rows, info = benchmark(n, prep, .001 if prep == "vacuum" else t0, cfg)
    else:
        rows, info = spatial(model, n, prep, t0, end, cfg)
    if rows[-1]["t"] != end or not np.isfinite([r["error"] for r in rows]).all():
        raise ArithmeticError("invalid or incomplete trajectory")
    worst = max(rows, key=lambda r: r["error"])
    return dict(**key, peak=worst["error"], peak_t=worst["t"], final=rows[-1]["error"],
                motion=max(r["motion"] for r in rows), **info), [dict(**key, **r) for r in rows]


def cases():
    for prep in ("seeded", "edges", "iid"):
        yield "SWSSB", 16, prep, 0., 1.
    for n, prep, start, end in spin.cases():
        yield "S120", n, prep, start, end
    for t in (4., 1.):
        for n in (64, 128, 256):
            yield "pump", n, "thermal", t, t+.5
    # Large-loss controls. Same generators, supplied long-range correlations.
    yield "SWSSB", 16, "pair", 0., 1.
    yield "S120", 10, "pair", 0., 1.
    for n in (64, 128, 256):
        yield "pump", n, "pair", 0., .5
    # Earlier times and original pure preparations, including opening errors.
    yield "S120", 10, "polarized", .125, .25
    yield "S120", 10, "quench", 0., 1.
    for n in (64, 128, 256):
        yield "pump", n, "thermal", .125, .625
        yield "pump", n, "vacuum", 0., .5


def run():
    runs, ends = [], []
    for case in cases():
        model, n, prep, start, end = case
        variants = {"controlled": SHARED}
        if prep == "pair" and n <= 64:
            fixed = replace(SHARED, curvature=0.)
            variants.update(rk3=fixed, rk4=replace(fixed, fixed4=True),
                            twice=replace(fixed, fixed4=True, subdivisions=2))
        for method, cfg in variants.items():
            stats, rows = measure(*case, method, cfg)
            print(case, method, stats["peak"], stats["seconds"], flush=True)
            runs.append(stats)
            ends.extend(rows)
    save("comparison", runs)
    save("endpoints", ends)


if __name__ == "__main__":
    run()
