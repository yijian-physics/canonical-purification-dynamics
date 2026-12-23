"""Check physical endpoints, consistency of raw evidence, and all prefix classifications."""

import sys, platform, os, hashlib, json
from dataclasses import asdict
import numpy as np
import pandas as pd
import scipy, matplotlib
from .config import BASE, JOBS, METHODS, HERE, OUT, read, save, sha, rawlog, snap, GRID
from .extra import EXTRA
from .variants import VARIANTS
from .worker import load, digest, solver, THREADS, POLICY
from .grade import path
from .serial import CASES, measure
from ..unified_four_regimes.run import sources

ALL = {**JOBS, **EXTRA, **VARIANTS}


def configuration():
    environment = dict(
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,
        pandas=pd.__version__,
        cpu_count=os.cpu_count(),
        threads={k: os.environ[k] for k in THREADS},
    )
    return dict(
        remote="https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics.git",
        reviewed=BASE,
        fetched=BASE,
        branch="research/unified-four-regime-figure",
        study="research/multilayer-four-regime-scaling",
        archived_dependencies=sources(),
        study_code={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        environment=environment,
        environment_sha256=hashlib.sha256(
            json.dumps(environment, sort_keys=True).encode()
        ).hexdigest(),
        inputs={p.stem: read(p) for p in sorted((OUT / "inputs").glob("*.json"))},
        frozen_grid=GRID,
        limit=dict(observer_seconds=600, worker_mib=2048, clock_overhead_seconds=150),
        criterion="raw + observer radius + 2e-6 < 0.01 at every event including setup",
        lift=read(POLICY)["new"],
        siip=asdict(solver.Policy()),
        runs=ALL,
        serial_pairs=CASES,
    )


def audit(snapshots=False):
    measure(False)
    e, p, c, rest = [
        pd.read_csv(OUT / (file + ".csv"), float_precision="round_trip")
        for file in ("per_map", "summary", "completion", "restart")
    ]
    assert set(e.run) == set(ALL) and len(c) == sum(
        len(j.get("arms", METHODS)) for j in ALL.values()
    )
    assert len(e) == len(e.drop_duplicates(["run", "method", "event"]))
    n_outputs = 0
    for key, j in ALL.items():
        obs = read(path(key))
        assert obs["stop"] == "complete"
        if not j["drive"]:
            matrix = np.array([[1 - j["q"], j["q"]], [j["q"], 1 - j["q"]]])
            for row in obs["rows"]:
                if "effective" in row:
                    expect = np.linalg.matrix_power(matrix, row["layer"])[1, 0]
                    assert abs(expect - row["effective"]) < 1e-14
                    if row["layer"] == j["depth"] and j["target"]:
                        assert abs(expect - j["target"]) < 1e-14
        for m in j.get("arms", METHODS):
            log = read(rawlog(key, m))
            g = e[(e.run == key) & (e.method == m)]
            assert len(g) == 1 + sum("output" in r for r in log["calls"])
            for i, (r, x) in enumerate(zip(obs["rows"], g.itertuples())):
                assert (
                    x.k == r["k"]
                    and x.event == i
                    and r[m]["raw"] == x.raw
                    and x.upper == x.raw + x.radius + 2e-6
                )
                if snapshots:
                    assert digest(load(snap(key, m, i))) == (
                        log["entered"] if not i else log["calls"][i - 1]["output"]
                    )
                if x.kind == "map":
                    for w in (4, 6):
                        assert r[f"L{w}"] == getattr(x, f"L{w}") and getattr(
                            x, f"L{w}"
                        ) >= -getattr(x, f"e{w}")
                    if m == "lift":
                        assert r["actual"] == r[f"L{r['width']}"] == x.actual
                    if j["q"] == 0.5 and not j["drive"] and x.layer > 1:
                        assert x.L4 == x.L6 == x.change == 0
                if x.kind == "rotate":
                    assert j["drive"] and x.change > 0 and abs(x.L4) < x.e4
            n_outputs += len(g) - 1
            ok = (g.upper < 0.01).cummin()
            assert ((g.prefix == "pass") == ok).all()
            for r in p[(p.run == key) & (p.method == m)].itertuples():
                a = g[g.layer <= r.depth]
                assert a.raw.max() == r.peak and a.raw.iloc[-1] == r.final
                assert (r.status == "pass") == bool(r.complete and (a.upper < 0.01).all())
                assert abs(a.L4.sum() - r.sum4) < 1e-12 and a.L4.max() == r.peak4
    assert len(rest) == 76
    for row in rest.itertuples():
        x = e[(e.run == row.key) & (e.method == row.method) & (e.k == row.k)].raw
        assert len(x) == 1 and abs(x.iloc[0] - row.propagated) < 1e-7
    # Do not require the pilot values. Compare the archived layer against the dense spin grades.
    archived = pd.read_csv(HERE.parent / "unified_four_regimes/per_map.csv")
    for case, a in archived.groupby("case"):
        for m in METHODS:
            r = e[(e.run == "r9" + case) & (e.method == m) & (e.layer == 1)]
            assert np.max(abs(r.raw.to_numpy() - 0.01 * a[m + "_error_pct"].to_numpy())) < 2e-7
            for w in ("4", "6"):
                assert np.max(abs(r["L" + w].to_numpy() - a["loss" + w].to_numpy())) < 1e-9
    print(
        len(ALL),
        "paths",
        n_outputs,
        "outputs",
        len(p),
        "prefixes",
        len(c),
        "arms",
        len(rest),
        "restarts",
        sum(c.solver != "complete"),
        "solver stops",
        sum(e.point == "uncertain"),
        "inconclusive events",
    )
    if snapshots:
        print("Verified all first-repetition snapshots by physical-core digest")
    save(OUT / "manifest.json", configuration())


if __name__ == "__main__":
    audit("--snapshots" in sys.argv)
