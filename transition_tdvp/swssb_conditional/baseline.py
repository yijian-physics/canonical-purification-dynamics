"""Measured optimized S-II-P baseline for each preparation, and original lift."""

import argparse
from time import perf_counter, process_time
import numpy as np
from ..adaptive_stabilized.scan_tdvp import parity_round
from ..compact_siip.ring import Adapter
from ..compact_siip.ring_study import rss_mib
from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_observer import vector
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from ..unified_siip.ring import probes
from ..local_lift_comparison.ring import RingState
from .study import (
    MARKS,
    initial_population,
    clocks,
    exact_populations,
    physical_sweep,
    write,
)


def pair_train(root, n, cap):
    # A flip of the last physical bit identifies the two charge sectors. Every
    # interior prefix and Schmidt space keeps its physical charge label.
    odd = root.reshape(-1, 2)[:, ::-1].ravel()
    _, cores, _ = parity_round(odd, n, cap)
    charges = [np.array([0])]
    for a in cores[:-1]:
        mask = (charges[-1][:, None] ^ np.arange(2)).ravel() == 1
        weights = (a.reshape(-1, a.shape[-1])[mask] ** 2).sum(axis=0)
        charges.append((weights > 0.5).astype(int))
    cores[-1] = cores[-1][:, ::-1, :]
    return tt.Train(cores, charges + [np.array([0])])


class PairAdapter(Adapter):
    def initial(self):
        return pair_train(np.sqrt(initial_population(self.n, "pairs")), self.n, 2)

    def open(self, t, cap, work):
        # Small-ring finite-channel opening only. Subsequent force calls use X².
        p = physical_sweep(initial_population(self.n, "pairs"), self.n, self.alpha, t)
        x = pair_train(np.sqrt(np.maximum(p, 0)), self.n, cap)
        return x, dict(
            kind="positive symmetric split opening",
            compression=float(np.linalg.norm(vector(x) - np.sqrt(np.maximum(p, 0)))),
        )

    def positivity(self, x):
        words = probes(x.n).copy()
        words[:, -1] ^= 1
        words = np.unique(words, axis=0)
        a = np.ones((len(words), 1))
        for j, core in enumerate(x.a):
            a = np.einsum("bi,bij->bj", a, core[:, words[:, j], :].transpose(1, 0, 2))
        even = tt.uniform(x.n)
        even.a[-1] = even.a[-1][:, ::-1, :]
        even.q[-1] = np.array([0])
        return dict(
            negative=max(float(np.linalg.norm(a.clip(max=0))), -tt.dot(x, even)),
            checked=len(words),
            kind="physical even amplitudes",
        )


def run(
    method,
    n,
    alpha,
    prep,
    cap,
    dt=0.25,
    horizon=8.0,
    atol=0.0008,
    seconds=180.0,
    region=5,
):
    wall, cpu = perf_counter(), process_time()
    times, states = [], []
    actions = 0
    stop = "horizon"
    if method == "siip":
        model = (PairAdapter if prep == "pairs" else Adapter)(n, alpha)
        cfg = Config(
            cap=cap,
            max_cap=cap,
            opening=0.01 if prep == "pairs" else 0.0,
            step=0.04,
            max_dt=0.4,
            atol=atol,
            adaptive_bond=False,
            work_factor=2,
            positivity_tol=0.01,
            reuse_endpoint_force=True,
            seconds=seconds,
            solver=SolverConfig(iterations=96, rtol=1e-5),
        )
        for t, x, rec in evolve(
            model, horizon, cfg, [v for v in MARKS if v <= horizon]
        ):
            if rec.get("stopped"):
                stop = rec.get("reason", rec["kind"])
            if rec["accepted"]:
                times.append(t)
                states.append(x.a)
            actions += sum(s["matvecs"] for s in rec["stages"] if not s.get("reused"))
    elif method == "original":
        x = RingState(n, cap)
        if prep == "pairs":
            x.tensors = pair_train(np.sqrt(initial_population(n, prep)), n, cap).a
        for t in clocks(horizon, dt):
            if times:
                h = (t - times[-1]) / 2
                for j in [*range(n), *reversed(range(n))]:
                    x.update(j, h, alpha, 3, min(n, region), False)
            times.append(t)
            states.append([c.copy() for c in x.tensors])
        actions = x.gates
    else:
        raise ValueError("unknown baseline")
    elapsed, cpus, rss = perf_counter() - wall, process_time() - cpu, rss_mib()
    rows = []
    tick = perf_counter()
    if n >= 18:
        from .locality import references as observe
    else:
        observe = exact_populations
    for t, cores, p in zip(times, states, observe(n, alpha, prep, times)):
        x = cores[0][0]
        for c in cores[1:]:
            x = (x @ c.reshape(len(c), -1)).reshape(-1, c.shape[-1])
        x = x.ravel()
        rows.append(
            dict(
                t=t,
                signed=float(np.linalg.norm(x - np.sqrt(np.maximum(p, 0)))),
                bond=max(c.shape[-1] for c in cores),
            )
        )
    summary = dict(
        method=method,
        stop=stop,
        n=n,
        alpha=alpha,
        prep=prep,
        cap=cap,
        dt=dt if method == "original" else None,
        atol=atol if method == "siip" else None,
        seconds_budget=seconds if method == "siip" else None,
        region=region if method == "original" else None,
        horizon=horizon,
        reached=times[-1],
        peak=max(r["signed"] for r in rows),
        steps=len(times) - 1,
        actions=actions,
        peak_bond=max(r["bond"] for r in rows),
        cpu_s=cpus,
        wall_s=elapsed,
        rss_mib=rss,
        observer_s=perf_counter() - tick,
    )
    key = f"baseline_{method}_{prep}_n{n}_a{alpha:g}_c{cap}_t{horizon:g}" + (
        f"_tol{atol:g}" if method == "siip" else f"_dt{dt:g}_r{region}"
    )
    write(key, summary, rows)
    print(key, summary["reached"], summary["peak"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["siip", "original"])
    p.add_argument("n", type=int)
    p.add_argument("alpha", type=float)
    p.add_argument("prep", choices=["uniform", "pairs"])
    p.add_argument("cap", type=int)
    p.add_argument("--dt", type=float, default=0.25)
    p.add_argument("--horizon", type=float, default=8.0)
    p.add_argument("--atol", type=float, default=0.0008)
    p.add_argument("--seconds", type=float, default=180.0)
    p.add_argument("--region", type=int, default=5)
    run(**vars(p.parse_args()))
