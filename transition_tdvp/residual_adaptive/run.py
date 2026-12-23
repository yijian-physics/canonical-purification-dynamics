"""Freeze jobs, then launch one timed trial at a time. Grading is a different process."""

import os, sys, platform, time, subprocess, shutil
from pathlib import Path
import numpy as np
import scipy
from ..adaptive_bond_scaling.design import read, save, design, path, hash_obj, sha, WORK
from ..noncommuting_drive.protocol import THREADS
from ..multilayer_scaling.worker import load, timed
from ..multilayer_scaling.driven import matrix
from .engine import Solver, groups

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SCALE_OUT", HERE / "data")).resolve()
PLAN = DATA / "plan.json"
BASE = "7bd084e651a7d29fbb3e49f13b0c7abe9d920c0d"
MODES = dict(
    full={},
    six=dict(cap=6),
    local=dict(cap=8),
    memoryless=dict(feedback=False),
    tight=dict(feedback=False, tight=0.25),
    single=dict(adapt=False),
    raw=dict(mode="raw"),
    end=dict(mode="end"),
    group=dict(mode="prefix", adapt=False),
)


def schedule(c, d):
    if c == "transfer":
        from .transfer import _schedule

        return _schedule()[-1]
    return design(c, d)[-1]


def jobs():
    for t in ("b", "d"):
        for s in ("uniform", "half", "weak", "zero", "forty", "merged", "split"):
            for d in [75, 100] if s == "uniform" else [75, 5] if s == "half" else [5]:
                for rep in range(1, 4 if d == 75 or d == 5 and s in ("weak", "half") else 2):
                    for m in ("lift", "siip") if rep % 2 else ("siip", "lift"):
                        c = "9" + t + s
                        yield c, d, m, "full", rep
                        if rep != 1:
                            continue
                        if s == "split":
                            for k in ("raw", "end", "group"):
                                yield c, d, m, k, rep
                        if (
                            s == "uniform" and d == 75 or s in ("weak", "half") and d == 5
                        ) and t == "d":
                            for k in ("memoryless", "tight", "single"):
                                yield c, d, m, k, rep
                            if m == "lift":
                                for k in ("six", "local"):
                                    yield c, d, m, k, rep
                        if t == "b" and d == 75 and m == "lift" and s == "uniform":
                            yield c, d, m, "six", rep
    for m in ("lift", "siip"):
        yield "transfer", 3, m, "full", 1


def tag(j):
    return "-".join(map(str, j))


def freeze():
    configs = {}
    for c, d, *_ in jobs():
        key = f"{c}-{d}"
        if key in configs:
            continue
        e = schedule(c, d)
        configs[key] = dict(
            D=d,
            events=len(e),
            baths=sum(i["op"] == "bath" for i in e),
            groups=len(groups(e, "prefix")),
            schedule=hash_obj(e),
            source=sha(path(c)) if c != "transfer" else sha(HERE / "transfer.py"),
        )
    save(
        PLAN,
        dict(
            reviewed=BASE,
            fetched=BASE,
            start=time.time_ns(),
            system=platform.platform(),
            machine=platform.machine(),
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            engine=sha(HERE / "engine.py"),
            threads={k: os.environ[k] for k in THREADS},
            seed="deterministic, no samples",
            fixed=["published", "tail1500", "short"],
            candidates=MODES,
            solver="full",
            budget_wall=1200,
            rss=2050,
            workspace_per_matrix=8388608,
            stream=read(DATA / "streaming_plan.json"),
            kick_baseline=0.001,
            guarded_peak_strictly_below=0.01,
            accept="input, conversion and every original output. Endpoint-only ineligible",
            policy="Two-block within per-matrix workspace, otherwise inherited streaming dispatch per streaming plan.",
            publish="Same solver passes both 374-event runs with omitted lower bounds over .01, retains earlier passing D5, full comparisons, validation and tests.",
            repeats="3 alternating independent D75 and N9 short weak/half full trials. Others once. D100 if D75 passes. Extended/ablation jobs subordinate to coverage.",
            specs=configs,
            jobs=[tag(j) for j in jobs()],
        ),
    )


def trace(t):
    return DATA / "runs" / (t + ".json.gz")


def score(t):
    return DATA / "scores" / (t + ".json.gz")


def scratch(t):
    return WORK / "block" / t


def run(t):
    c, depth, method, key, rep = t.split("-")
    plan = read(PLAN)
    assert __debug__ and all(os.environ.get(k) == "1" for k in THREADS)
    assert t in plan["jobs"] and plan["engine"] == sha(HERE / "engine.py")
    e = schedule(c, int(depth))
    spec = plan["specs"][c + "-" + depth]
    assert spec["schedule"] == hash_obj(e)
    if c == "transfer":
        from .transfer import transfer

        y = transfer()[0]
        assert sha(HERE / "transfer.py") == spec["source"]
    else:
        assert sha(path(c)) == spec["source"]
        y = load(path(c))
    o = plan["candidates"][key].copy()
    mode = o.pop("mode", "prefix")
    start = time.time_ns()

    def setup():
        x = y if isinstance(y, np.ndarray) else matrix(y)
        assert x.nbytes <= plan["workspace_per_matrix"]
        return Solver(x, method, len(e), **o), groups(e, mode)

    (a, g), cost = timed(setup)
    dest = scratch(t)
    dest.mkdir(parents=True, exist_ok=True)

    def store(i, s):
        np.savez(dest / f"{i}.npz", a=s[0][0], b=s[0][1], defect=s[1][0], scale=s[1][1])
        return sha(dest / f"{i}.npz")

    state = a.start
    rows = [dict(event=0, **cost, **a.meta, output=store(0, state))]
    wall, cpu = cost["wall"], cost["cpu"]
    status = "complete"
    for group in g:
        anchor = state
        for i, op in group:
            try:
                (state, row), cost = timed(lambda: a.update(anchor, op, i))
                wall += cost["wall"]
                cpu += cost["cpu"]
                assert all(np.isfinite(x).all() for p in state for x in p)
            except (AssertionError, np.linalg.LinAlgError, FloatingPointError, MemoryError) as exc:
                status = type(exc).__name__
                break
            rows.append(
                dict(
                    event=i,
                    **cost,
                    **row,
                    output=store(i, state),
                    q=op.get("q"),
                    boundary=i == group[-1][0],
                )
            )
            if i % 50 == 0:
                print(t, i, round(wall, 2), round(cpu, 2), flush=True)
            if cost["rss"] > plan["rss"] or wall > plan["budget_wall"]:
                status = "rss" if cost["rss"] > plan["rss"] else "time"
                break
        if status != "complete":
            break
    save(
        trace(t),
        dict(
            tag=t,
            plan=sha(PLAN),
            schedule=spec["schedule"],
            start=start,
            stop=status,
            calls=rows,
            cpu=cpu,
            wall=wall,
            rss=max(r["rss"] for r in rows),
            mode=mode,
        ),
    )
    print(t, status, rows[-1]["event"], round(cpu, 2), round(wall, 2), flush=True)


def batch(tags):
    for t in tags:
        if score(t).exists():
            continue

        def launch(mod, arg):
            subprocess.run([sys.executable, "-B", "-m", __package__ + "." + mod, *arg], check=True)

        if not trace(t).exists():
            launch("run", ["one", t])
        launch("grade", [t])
        if os.environ.get("KEEP_BLOCK", "") != "1" and t not in (
            "9dhalf-75-lift-full-1",
            "9bhalf-75-lift-full-1",
        ):
            shutil.rmtree(scratch(t))


if __name__ == "__main__":
    op, *args = sys.argv[1:]
    if op == "freeze":
        freeze()
    elif op == "one":
        run(*args)
    elif op == "batch":
        batch(args or read(PLAN)["jobs"])
    else:
        raise ValueError(op)
