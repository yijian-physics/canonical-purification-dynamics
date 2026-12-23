"""Offline signed observers and accounting for fixed-time reconstruction."""

import argparse
import csv
from pathlib import Path
import resource
import os
import sys
from time import perf_counter
import numpy as np
from .model import TC, TIMES, baseline
from dataclasses import replace
from .evolution import mainpath, mixed, POLICY, EXPOSURE
from .reference import rho, root, corr

OUT = Path(__file__).with_name("siip_data")
CACHE = Path(os.environ.get("DYNAMICAL_CACHE", "/private/tmp"))
DATA = CACHE / "dm_siip"


def save(name, rows, directory=OUT):
    directory.mkdir(exist_ok=True)
    with (directory / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def measure(y, target):
    e = np.linalg.eigvalsh(y)
    return dict(
        error=np.linalg.norm(y - target),
        norm_drift=abs(np.linalg.norm(y) - 1),
        herm=np.linalg.norm(y - y.conj().T),
        negative=np.linalg.norm(e[e < 0]),
        C=corr(y),
    )


def summary(rows):
    worst = max(rows, key=lambda a: a["error"])
    return dict(
        peak=worst["error"],
        peak_t=worst["t"],
        peak_layer=worst["layer"],
        peak_u=worst["u"],
        final=rows[-1]["error"],
        common_peak=max(r["error"] for r in rows if r["anchor"]),
        neg=max(r["negative"] for r in rows),
        drift=max(r["norm_drift"] for r in rows),
        max_skew=max(r["herm"] for r in rows),
        success=worst["error"] + 2.0e-6 < 0.01,
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 2**10),
    )


def record(n, V, method, trial=0):
    case = dict(n=n, V=V, method=method, trial=trial)
    cfg = POLICY
    h, cut, end, exposure = 0.001, 1.0e-5, 1.2, EXPOSURE
    if method == "guarded":
        cfg = replace(cfg, curvature=0.0015, motion=0.18)
    if method == "refined":
        cfg = replace(cfg, curvature=1.0e-4, motion=0.12)
        h, exposure = 0.0005, 11.0
    if method == "half_open":
        h = 0.0005
    if method == "late":
        end = 8.0
    if method == "weak_floor":
        cut = 1.0e-9
    if method == "coarse":
        cfg = replace(cfg, curvature=0.006, motion=0.32)
    if method == "original":
        states, w = baseline(n, V, end)
        path = [(t, y, None, None, None) for t, y in states]
        w["setup"] += w.pop("init")
        for key in ("n", "V", "end"):
            w.pop(key)
    else:
        path, w = mainpath(n, V, cfg, h, end, cut)
    base = w["setup"] + w["opening"]
    begin = perf_counter()
    initial = np.zeros((2**n,) * 2, complex)
    initial[0, 0] = 1
    rows = [
        dict(
            **case,
            phase="A",
            t=0.0,
            u=0.0,
            layer=-1,
            anchor=True,
            standalone=0.0,
            **measure(initial, initial),
        )
    ]
    anchors = {}
    for t, y, elapsed, calls, retries in path:
        cost = base + elapsed if elapsed is not None else None
        anchor = t in TIMES or t == end
        rows.append(
            dict(
                **case,
                phase="A",
                t=t,
                u=0.0,
                layer=-1,
                anchor=anchor,
                standalone=cost,
                calls=calls,
                retries=retries,
                **measure(y, root(rho(n, V, t))),
            )
        )
        if anchor:
            anchors[t] = y, cost
    obs = perf_counter() - begin
    if method in ("active", "guarded"):
        dest = DATA / method
        dest.mkdir(exist_ok=True, parents=True)
        for t, (y, _) in anchors.items():
            np.save(dest / f"{n}_{V:.1f}_A_{t:.9f}", y)
    runs = [
        dict(
            **case,
            phase="A",
            t=end,
            h=h,
            cutoff=cut if method != "original" else "",
            curvature=cfg.curvature,
            observer=obs,
            standalone=base + w["seconds"],
            amortized=base + w["seconds"],
            **summary(rows),
            **w,
        )
    ]
    print(case, "A", runs[0]["peak"], runs[0]["standalone"], flush=True)
    if method in ("original", "half_open", "weak_floor", "late"):
        return runs, rows
    extra = 0.0
    for t, (y, cost) in anchors.items():
        if method == "refined" and t not in (0.001, TC, 1.2):
            continue
        path, work = mixed(y, n, t, cfg, exposure, cut)
        tick = perf_counter()
        a = rho(n, V, t)
        last = -1
        check = []
        for i, u, det, z, elapsed, calls, retries in path:
            if last != i:
                start = a
                last = i
            idx = np.arange(2**n) ^ (5 << (n - i - 3))
            p = -0.5 * np.expm1(-2 * u)
            a = (1 - p) * start + p * start[np.ix_(idx, idx)]
            if det:
                a = a[np.ix_(idx, idx)]
            check.append(
                dict(
                    **case,
                    phase="B",
                    t=t,
                    u=u,
                    layer=i // 2,
                    det=det,
                    anchor=False,
                    calls=calls,
                    retries=retries,
                    layer_s=elapsed,
                    **measure(z, root(a)),
                )
            )
        target = root(rho(n, V, t, True))
        check.append(
            dict(
                **case,
                phase="B",
                t=t,
                u=u,
                layer=i // 2,
                det=det,
                anchor=True,
                **measure(z, target),
            )
        )
        diff = np.linalg.norm(root(a) - target)
        obs = perf_counter() - tick
        if method in ("active", "guarded"):
            np.save(dest / f"{n}_{V:.1f}_B_{t:.9f}", z)
        rows.extend(check)
        data = {
            k: sum(d[k] for d in work)
            for k in (
                "seconds",
                "setup",
                "steps",
                "forces",
                "matvecs",
                "missed",
                "rejects",
                "solve",
                "rhs",
                "unitary",
            )
        }
        data.update({k: max(d[k] for d in work) for k in ("maxdim", "bond", "maxres", "discard")})
        add = data["seconds"] + data["setup"] + data["unitary"]
        extra += add
        runs.append(
            dict(
                **case,
                phase="B",
                t=t,
                h=h,
                cutoff=cut,
                curvature=cfg.curvature,
                observer=obs,
                standalone=cost + add,
                amortized=cost + extra,
                layer_s=add,
                spin_s=cost,
                u_final=u,
                finite_exposure_error=diff,
                **summary(check),
                **data,
            )
        )
    print(case, "B", max(r["peak"] for r in runs[1:]), runs[-1]["amortized"], flush=True)
    return runs, rows


def run(mode):
    runs, rows = [], []
    cases = []
    for n in [9] if mode == "scale" else [5, 7]:
        for V in (0.0, 0.5):
            methods = {
                "primary": ["active"] * 3,
                "paired": ["guarded"] * 3,
                "ablation": ["coarse", "half_open", "refined", "late"],
                "scale": ["scale"],
                "baseline": ["original"],
            }[mode]
            for i, key in enumerate(methods):
                cases.append((n, V, key, i if mode in ("primary", "paired") else 0))
    for request in cases:
        a, b = record(*request)
        runs.extend(a)
        rows.extend(b)
        save(mode, runs)
        save(mode + "_endpoints", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["primary", "ablation", "scale", "baseline", "paired"])
    run(parser.parse_args().mode)
