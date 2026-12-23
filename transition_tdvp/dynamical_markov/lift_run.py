"""Fresh A trajectories and independent fixed-time B reconstructions."""

import argparse
import csv
import gzip
import io
from pathlib import Path
import resource
import sys
from time import perf_counter as tick

import numpy as np
from factor_tdvp.tangent_solver import matrix, tn
from . import reference as ref
from .lift import Lift, grid, reconstruct, strang
from .lift_observe import Prefix, quality

OUT = Path(__file__).with_name("lift_data")
TC = np.log(2.0)
TIMES = sorted(
    [0.0, 0.001, 0.01, 0.2, 1.0, 1.2, TC]
    + [TC + d for d in [-0.1, -0.01, -0.001, 0.001, 0.01, 0.1]]
)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 2**10
    )


def trial(n, V, w, r, cap, dt, trial_id=0, *, late=False, cache=None, repeat=False):
    times = list(TIMES)
    if late:
        times = sorted(times + [np.log((n - 1) // 2) / 0.6, 2.0, 4.0, 6.0, 8.0])
    header = dict(n=n, V=V, w=w, r=r, cap=cap, dt=dt, trial=trial_id)
    endpoints, gates = [], []
    detailed = (n <= 7 or (n == 9 and w >= 8)) and not repeat
    aside = 0.0
    before = tick()
    model = Lift(n, w, r, cap)
    setup = tick() - before
    elapsed, extra = setup, 0.0
    obs = tick()
    prefix = Prefix(ref.rho(n, V, 0.0)) if detailed else None
    aside += tick() - obs
    for step, (t, h, anchor) in enumerate([(0.0, 0.0, True)] + list(grid(times, dt))):
        for phase in ("A", "B") if anchor and t <= 1.2 else ("A",):
            meta = dict(**header, phase=phase, t=t, step=step)
            start = tick()
            run = model if phase == "A" else model.duplicate()
            ops = (strang(n, V, h) if h else []) if phase == "A" else reconstruct(n, t)
            cost = tick() - start
            obs = tick()
            exact = (prefix if phase == "A" else Prefix(ref.rho(n, V, t))) if detailed else None
            aside += tick() - obs
            worst = 0.0
            for idx, op in enumerate(ops):
                start = tick()
                left, width, gate, cut = run.step(op)
                cost += tick() - start
                if detailed:
                    obs = tick()
                    detail = exact.advance(op, left, width, gate)
                    err = np.linalg.norm(matrix(run.y) - exact.y)
                    worst = max(err, worst)
                    gates.append(
                        dict(
                            **meta,
                            i=idx,
                            kind=op.kind,
                            j=op.j,
                            p=op.arg,
                            left=left,
                            width=width,
                            error=err,
                            cut=cut,
                            **detail,
                        )
                    )
                    aside += tick() - obs
            if phase == "A":
                elapsed += cost
                layer = 0.0
            else:
                extra += cost
                layer = cost
            obs = tick()
            if n <= 9:
                y = matrix(run.y)
                target = ref.root(ref.rho(n, V, t, phase == "B"))
                if phase == "B" and detailed:
                    assert np.linalg.norm(exact.y - target) < 1.0e-6
                score = quality(y, target)
                score["corr"] = ref.corr(target)
                if cache and anchor:
                    cache.mkdir(parents=True, exist_ok=True)
                    np.save(cache / f"{n}_{V:.1f}_{phase}_{t:.9f}_{w}.npy", y)
            else:
                target = ref.root_mpo(n, t, phase == "B")
                score = dict(
                    error=tn.distance(run.y, target),
                    norm_drift=abs(tn.norm(run.y) - 1),
                    corr=ref.dimer_data(t, phase == "B")[0] ** ((n - 1) // 2),
                )
            split = np.linalg.norm(exact.y - target) if detailed and phase == "A" else None
            aside += tick() - obs
            endpoints.append(
                dict(
                    **meta,
                    anchor=int(anchor),
                    **score,
                    split=split,
                    prefix_peak=worst if detailed else None,
                    standalone_s=elapsed + layer,
                    bath_s=layer,
                    amortized_s=elapsed + extra,
                    setup_s=setup,
                    observer_s=aside,
                    rss_mib=rss(),
                    **run.bill(),
                )
            )
    print(
        header,
        "peak",
        max(x["error"] for x in endpoints),
        "cost",
        endpoints[-1]["amortized_s"],
        "observer",
        aside,
        flush=True,
    )
    return endpoints, gates


def save(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if path.suffix == ".gz":
        f = io.TextIOWrapper(gzip.GzipFile(path, mode="wb", mtime=0), newline="")
    else:
        f = path.open("w", newline="")
    with f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def endpoint_path(out, group):
    extension = ".csv" if group in ("primary", "refine", "nine", "scale") else ".csv.gz"
    return out / (group + "_endpoints" + extension)


def tasks(group):
    for n in (5, 7):
        for V in (0.0, 0.5):
            if group == "primary":
                for w in sorted({4, n - 1, n}):
                    yield (n, V, w, min(n, w + 2), min(32, 4 ** (n // 2)), 0.05), {}
            if group == "controls":
                for w, r, cap, dt in [
                    (4, 4, 16, 0.05),
                    (3, 4, 8, 0.05),
                    (n, n, 8, 0.1),
                    (n, n, 16, 0.05),
                    (n, n, 16, 0.1),
                    (n, n, 16, 0.025),
                ]:
                    if cap == 16 and dt == 0.05 and w == n and n == 5:
                        continue
                    yield (n, V, w, r, cap, dt), {}
            if group == "late":
                for w in (4, n):
                    yield (
                        (n, V, w, min(n, w + 2), 4 ** (n // 2) if w == n else 16, 0.05),
                        dict(late=True),
                    )
            if group == "repeat":
                for trial_id in range(1, 4):
                    for w, cap, dt in [
                        (4, min(32, 4 ** (n // 2)), 0.05),
                        (n, 4 ** (n // 2), 0.05),
                        (n, 4 ** (n // 2), 0.1),
                        (n, 8, 0.1),
                    ]:
                        yield (n, V, w, min(n, w + 2), cap, dt, trial_id), dict(repeat=True)
    if group == "long_scale":
        for n in (17, 33, 65, 129):
            yield (n, 0.0, 4, 5, 8, 0.1), dict(late=True)
    if group == "nine":
        for V in (0.0, 0.5):
            yield (9, V, 9, 9, 256, 0.08), {}
    if group == "refine":
        for V in (0.0, 0.5):
            yield (7, V, 7, 7, 64, 0.05), {}
    if group == "halo":
        for V in (0.0, 0.5):
            for w, r, cap, dt in (
                (4, 7, 64, 0.05),
                (6, 7, 64, 0.05),
                (7, 7, 64, 0.1),
                (7, 7, 48, 0.08),
                (6, 6, 16, 0.05),
                (5, 7, 32, 0.05),
            ):
                yield (7, V, w, r, cap, dt), {}
    if group == "scale":
        for n in (9, 17, 33, 65):
            for V in (0.0, 0.5) if n == 9 else (0.0,):
                yield (n, V, 4, 5, 8, 0.05), {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group",
        choices=[
            "primary",
            "controls",
            "repeat",
            "late",
            "scale",
            "refine",
            "halo",
            "nine",
            "long_scale",
        ],
    )
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    if a.cache and a.group not in ("primary", "refine"):
        raise ValueError("only primary results exported as bridge inputs")
    a.out.mkdir(exist_ok=True, parents=True)
    ends, gates = [], []
    for args, kwargs in tasks(a.group):
        rows, sub = trial(*args, cache=a.cache, **kwargs)
        ends.extend(rows)
        gates.extend(sub)
        save(endpoint_path(a.out, a.group), ends)
    if gates:
        save(a.out / (a.group + "_gates.csv.gz"), gates)


if __name__ == "__main__":
    main()
