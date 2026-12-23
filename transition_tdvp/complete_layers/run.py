"""Freeze the settings, then run single-threaded trials in separate processes."""

import json, hashlib, platform, resource, sys, time, os, subprocess, shutil
import numpy as np, scipy
from .common import (
    DATA,
    WORK,
    HERE,
    read,
    save,
    sha,
    file,
    load,
    bond,
    parse,
    channel,
    cases,
    schedule,
)
from . import lift, projected

BASE = "219eede4ac8f55b741d5c978eb3f089f530a660a"
N = (8, 10, 12, 16, 24, 32)
THREADS = "VECLIB_MAXIMUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS".split()
PLAN = DATA / "plan.json"


def settings(a, key):
    if key == "S":
        return dict(scale=1.0)
    return dict(w=a + 2 if key == "L" else 5, before=1 if key in ("L", "R") else 2, tol=0.0007)


def jobs(n):
    for case in cases(n):
        methods = ["L", "W", "S"] + (["R"] if case[0] == "B" and n <= 10 else [])
        # Headline timing comparisons are the unbiased arms. The reversed
        # placement is a separate development measurement.
        for r in range(1, 4 if n <= 10 and case.endswith("0") else 2):
            for k in methods if r % 2 else methods[::-1]:
                if r == 1 or k != "R":
                    yield f"{case}-{k}-{r}"


def digest(model, n):
    return hashlib.sha256(
        json.dumps([0.25, channel(model).tolist(), schedule(n, 1 if model == "A" else 2)]).encode()
    ).hexdigest()


def code():
    files = [
        HERE / (p + ".py") for p in ("lift", "projected", "spatial", "contract", "common", "run")
    ]
    files += [HERE.parent / "study_b_prepared_siip" / "solver.py"]
    return {str(f.relative_to(HERE.parent)): sha(f) for f in files}


def freeze():
    assert not PLAN.exists()
    specs = {}
    for n in N:
        for c in cases(n):
            model, _, j, h = parse(c)
            a = 1 if model == "A" else 2
            specs[c] = dict(
                n=n,
                J=j,
                eta=h,
                sites=a,
                maps=20 * n // a,
                schedule=digest(model, n),
                source=sha(file(c)),
                limit=2400 if n <= 10 else 210 if n == 12 else 40,
            )
    save(
        PLAN,
        dict(
            reviewed=BASE,
            fetched=BASE,
            branch="research/complete-layers-two-baths",
            start_ns=time.time_ns(),
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            system=platform.platform(),
            threads={k: os.environ[k] for k in THREADS},
            seed="deterministic",
            p=0.25,
            depths=[1, 6, 10, 20],
            specs=specs,
            policy="Fixed narrow L and wider W with left surplus. R is the right surplus comparison at 8 and 10. No grade selection. S is inherited orbit disabled.",
            options={str(a): {k: settings(a, k) for k in ("L", "W", "R", "S")} for a in [1, 2]},
            rss=1600,
            guard=2e-6,
            threshold=0.01,
            criterion="All graded upper errors strictly below threshold, input and conversion included. No shortened paths.",
            repeat="Three fresh trials of L, W, S at both zero-bias inputs for N=8,10 in alternating order. One otherwise. No ratio for failed or partial pairs.",
            jobs=[t for n in N for t in jobs(n)],
            implementation=code(),
        ),
    )


def path(t):
    return DATA / "runs" / (t + ".json.gz")


def grade(t):
    return DATA / "scores" / (t + ".json.gz")


def scratch(t):
    return WORK / "snap" / t


def ident(t):
    c, k, r = t.rsplit("-", 2)
    return c, k, int(r)


def rss():
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (
        2**20 if sys.platform == "darwin" else 1024
    )


def stamp():
    return time.process_time(), time.perf_counter()


def duration(t):
    return dict(cpu=time.process_time() - t[0], wall=time.perf_counter() - t[1], rss=rss())


def trial(t):
    plan = read(PLAN)
    assert t in plan["jobs"] and __debug__ and code() == plan["implementation"]
    assert all(os.environ[k] == "1" for k in THREADS)
    case, key, rep = ident(t)
    model, n, _, _ = parse(case)
    s = plan["specs"][case]
    a = s["sites"]
    assert sha(file(case)) == s["source"] and s["schedule"] == digest(model, n)
    y = load(file(case))
    o = plan["options"][str(a)][key]
    folder = scratch(t)
    folder.mkdir(exist_ok=True, parents=True)

    def store(i, y, factors):
        f = folder / f"{i}.npz"
        np.savez(f, *y, *factors)
        return sha(f)

    start = time.time_ns()
    t0 = stamp()
    events = schedule(n, a)
    F = channel(model)
    y = [g.copy() for g in y]
    setup = duration(t0)
    rows = [dict(m=0, layer=0, chi=bond(y), peak=bond(y), **setup, state=store(0, y, []))]
    wall = setup["wall"]
    status = "complete"
    failure = None
    for i, (l, sites) in enumerate(events, 1):
        fac = []
        t0 = stamp()
        try:
            if key == "S":
                z, u = projected.update(y, sites, F, plan["p"], seconds=s["limit"] - wall, **o)
            else:
                z, u = lift.update(y, sites, F, plan["p"], record=fac, **o)
            if z is None:
                status = u["status"]
            elif not all(np.isfinite(g).all() for g in z):
                status = "nonfinite"
        except (MemoryError, ArithmeticError, np.linalg.LinAlgError) as err:
            status = "workspace" if isinstance(err, MemoryError) else "numerical"
            u = {"error": str(err)}
        cost = duration(t0)
        wall += cost["wall"]
        call = dict(**cost, m=i, layer=l, j=sites[0], seam=sites[-1] < sites[0], **u)
        if status != "complete":
            failure = call
            break
        y = z
        rows.append(dict(**call, chi=bond(y), state=store(i, y, fac)))
        if i % (len(events) // 4) == 0:
            print(t, i, round(wall, 2), bond(y), flush=True)
        if cost["rss"] > plan["rss"] or wall > s["limit"]:
            status = "memory" if cost["rss"] > plan["rss"] else "time"
            break
    rec = dict(
        tag=t,
        start=start,
        plan=sha(PLAN),
        schedule=s["schedule"],
        source=s["source"],
        status=status,
        calls=rows,
        failure=failure,
        outputs=len(rows) - 1,
        wall=wall,
    )
    save(path(t), rec)
    print(t, status, len(rows) - 1, round(wall, 2), flush=True)


def batch(tags):
    for t in tags:
        if grade(t).exists():
            continue

        def child(mod, *args):
            subprocess.run(
                [sys.executable, "-Bu", "-m", __package__ + "." + mod, *args], check=True
            )

        if not path(t).exists():
            child("run", "one", t)
        c = ident(t)[0]
        n = parse(c)[1]
        if n == 12 and not (DATA / "refs" / (c + ".json.gz")).exists():
            continue
        child("score", t)
        if grade(t).exists() and not os.environ.get("LAYERS_KEEP"):
            shutil.rmtree(scratch(t))


if __name__ == "__main__":
    act, *args = sys.argv[1:]
    if act == "freeze":
        freeze()
    elif act == "one":
        trial(*args)
    elif act == "batch":
        batch(args or read(PLAN)["jobs"])
    else:
        raise ValueError(act)
