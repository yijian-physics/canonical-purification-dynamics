"""Physical SWSSB ring study. All trajectory observers run after propagation."""
import argparse
import copy
from pathlib import Path
from time import process_time, perf_counter

import numpy as np

from ..swssb_unconditioned.lift import Dense, step
from ..swssb_unconditioned.reference import populations
from ..swssb_unconditioned.sampler import advance_population, initial_population, score
from ..swssb_unconditioned.study import write
from .integrate import Controls, evolve
from .ring import Adapter, distant_pair, generator, rounded

OUT = Path(__file__).with_name("results")
QUARTERS = (.25, .5, .75, 1.)
PROBES = (.0625, .125, *QUARTERS, .375, .625, .875)
MESHES = {"base": np.arange(9)/8, "half_first": np.r_[0., .0625, np.arange(1, 9)/8],
          "fine": np.arange(17)/16}


def exact_errors(adapter, states):
    """Signed physical errors against full-word continuous-time populations."""
    if adapter.n > 16:
        raise ValueError("Use the population MPS observer for large rings")
    prep = .5 if adapter.prep == "iid" else adapter.prep
    refs = populations(adapter.n, adapter.alpha, [t for t, _ in states], prep)
    return np.array([np.linalg.norm(x.mps().dense()-np.sqrt(p))
                     for (_, x), p in zip(states, refs)])


def population_observer(adapter, cap):
    """Linear population MPS initialized independently of the root trajectory."""
    if adapter.prep != "pair":
        return initial_population(adapter.n, .5 if adapter.prep == "iid" else adapter.prep, cap)
    weights = np.array([[.45, .05], [.05, .45]])
    raw = distant_pair(adapter.n, weights)
    pop = rounded(raw, cap, normalize=True)[0].mps()
    pop.cap = cap
    return pop


def sample_states(adapter, states, lifts=None, probes=PROBES, seed0=41800):
    """Score stored states with the unconditioned two-source signed estimator.

    Both population approximations use separate linear physical time sweeps.
    'ref' estimates their mutual distance. Its error scale is a diagnostic
    independent of the sampling interval of 'siip'.
    """
    outputs = dict(states)
    n, alpha, prep = adapter.n, adapter.alpha, adapter.prep
    fine = population_observer(adapter, 32)
    coarse = population_observer(adapter, 24)
    rows = []
    previous = 0.
    for t in sorted(probes):
        for scale, observer in ((16, coarse), (32, fine)):
            steps = max(1, int(np.ceil(scale*(t-previous)-1.e-12)))
            for _ in range(steps):
                advance_population(observer, alpha, (t-previous)/steps)
        previous = t
        count = 32768 if t == 1 else 8192
        seed = seed0 + 100*n + 10*probes.index(t) + 10000*(prep == "pair")
        row = dict(n=n, alpha=alpha, prep=prep, t=t, seed=seed)
        for k, (kind, state) in enumerate((("siip", outputs[t].mps()), ("ref", coarse),
                                           ("lift", lifts.get(t) if lifts else None))):
            if state is not None:
                data = score(state, fine, count, seed+k, x_is_population=kind == "ref")
                row.update({kind+"_"+key: val for key, val in data.items()})
            elif lifts:
                # Lift states are defined on its quarter-time grid only.
                row.update({"lift_"+key.removeprefix("ref_"): ""
                            for key in row if key.startswith("ref_")})
        rows.append(row)
    return rows


def timed_lift(adapter, dense=False):
    if dense:
        root = Dense(adapter.n, .5 if adapter.prep == "iid" else adapter.prep)
    else:
        root = adapter.initial().mps()
        root.cap = 16
    outputs = {}
    cpu = wall = 0.
    for t in QUARTERS:
        tm, tc = perf_counter(), process_time()
        step(root, adapter.alpha, .25, 3, 3, "polar")
        cpu += process_time() - tc
        wall += perf_counter() - tm
        outputs[t] = root.dense() if dense else copy.deepcopy(root)
    return outputs, dict(cpu_s=cpu, wall_s=wall)


def trajectory(adapter, mesh, cap):
    """Shared unconditioned projected Sylvester driver with fixed work limits."""
    cfg = Controls(cap=cap, iterations=12, rtol=1.e-4)
    generator.cache_clear()
    tick = process_time()
    states, info = evolve(adapter, MESHES[mesh], cfg)
    cpu = process_time() - tick
    row = dict(n=adapter.n, alpha=adapter.alpha, prep=adapter.prep, mesh=mesh,
               cap=cap, iterations=cfg.iterations, rtol=cfg.rtol,
               cpu_s=cpu, **info)
    return states, row


def exact_study(prep):
    adapter = Adapter(16, prep=prep)
    jobs = [("base", 12)]
    if prep == "pair":
        jobs.extend([("base", 16), ("base", 24), ("base", 32), ("fine", 12)])
    jobs.append(("half_first", 12))
    targets = [*populations(16, .8, QUARTERS, .5 if prep == "iid" else prep)]
    lifts, lc = timed_lift(adapter)
    dense, dc = timed_lift(adapter, dense=True)
    lift_errors = [np.linalg.norm(lifts[t].dense()-np.sqrt(p)) for t, p in zip(QUARTERS, targets)]
    dense_errors = [np.linalg.norm(dense[t]-np.sqrt(p)) for t, p in zip(QUARTERS, targets)]
    rows = []
    for mesh, cap in jobs:
        states, row = trajectory(adapter, mesh, cap)
        errors = exact_errors(adapter, states)
        signed = [x.mps().dense() for _, x in states]
        data = {t: e for (t, _), e in zip(states, errors)}
        row.update(peak=max(errors), peak_t=states[np.argmax(errors)][0],
                   peak_quarters=max(data[t] for t in QUARTERS), final=errors[-1],
                   negative_norm=max(np.linalg.norm(np.minimum(x, 0)) for x in signed),
                   lift_peak=max(lift_errors), lift_final=lift_errors[-1],
                   lift_cpu_s=lc["cpu_s"], lift_wall_s=lc["wall_s"],
                   dense_lift_peak=max(dense_errors), dense_lift_final=dense_errors[-1],
                   dense_lift_cpu_s=dc["cpu_s"], dense_lift_wall_s=dc["wall_s"])
        rows.append(row)
        print(prep, mesh, cap, row["peak"], row["final"], row["cpu_s"], flush=True)
    return rows


def scaling(dest):
    rows, costs = [], []
    for prep in ("seeded", "pair"):
        for n in (16, 32, 64):
            adapter = Adapter(n, prep=prep)
            states, row = trajectory(adapter, "half_first", 12)
            lifts, cost = timed_lift(adapter)
            row.update(lift_cpu_s=cost["cpu_s"], lift_wall_s=cost["wall_s"])
            print(n, prep, "timing", row["cpu_s"], row["lift_cpu_s"], flush=True)
            samples = sample_states(adapter, states, lifts)
            check = {}
            if n == 16:
                check = dict(zip((t for t, _ in states), exact_errors(adapter, states)))
            for result in samples:
                result["exact_siip"] = check.get(result["t"], "")
            print(n, prep, "peak", max(r["siip_estimate"] for r in samples),
                  "final", samples[-1]["siip_estimate"], samples[-1]["lift_estimate"],
                  flush=True)
            rows.extend(samples)
            costs.append(row)
            write("ring_sampled", rows, dest)
            write("ring_timing", costs, dest)


def run(phase, dest=OUT):
    if phase == "sampled":
        scaling(dest)
    else:
        rows = []
        for prep in (("seeded", "iid", "edges") if phase == "small" else ("pair",)):
            rows.extend(exact_study(prep))
        write("ring_"+phase, rows, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("small", "sampled", "pair"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.phase, args.out)
