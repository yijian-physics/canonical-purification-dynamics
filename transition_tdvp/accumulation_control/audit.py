"""Independent checks of the observer, propagated tensors, clocks and acceptance envelope."""

import sys
import numpy as np
import pandas as pd
from .design import (
    JOBS,
    ARMS,
    DEV,
    RETEST,
    BASE,
    HERE,
    CONTROL,
    OUT,
    inputs,
    raw,
    scored,
    read,
    save,
    sha,
    schedule,
    snapshot,
)
from ..multilayer_scaling.worker import load, digest
from ..multilayer_scaling.audit import configuration
from .economy import NEW, origin
from .ablate import variants
from .tables import write


def manifest():
    config = configuration()
    cfg = {
        k: config[k]
        for k in (
            "environment",
            "environment_sha256",
            "remote",
            "archived_dependencies",
            "lift",
            "siip",
            "criterion",
        )
    }
    paths = {j["source"]: inputs(j) for j in JOBS.values()}
    source = {}
    for name, p in sorted(paths.items()):
        data = read(p.with_suffix(".json"))
        assert data["hash"] == digest(load(p))
        source[name] = dict(sha256=sha(p), metadata=data)
    return dict(
        **cfg,
        reviewed=BASE,
        branch="research/suppress-accumulation-lift-siip",
        files={
            str(p.relative_to(HERE.parent)): sha(p)
            for folder in (CONTROL, HERE)
            for p in sorted(folder.glob("*.py"))
        },
        inputs=source,
    )


def verify_online(k, j, arms, snapshots):
    sc = read(scored(k))
    first = sc["input"]
    assert first["raw"] + first["radius"] + 2e-6 < 0.01 and sc["stop"] == "complete"
    assert len(sc["rows"]) == 1 + len(list(schedule(j)))
    for e, r in zip(schedule(j), sc["rows"][1:]):
        assert all(r[key] == v for key, v in e.items())
        if e["j"] < 0:
            assert j["kind"] == "driven" and r["change"] > 0 and abs(r["L6"]) <= r["e6"]
        elif e["q"] == 0.5 and e["layer"] > 1 and j["kind"] != "driven":
            assert r["change"] == r["L4"] == r["L6"] == 0
        if e["index"] == j["m"] and j["kind"] in ("split", "near"):
            assert (
                abs(r["effective"] - (1 - (1 - 2 * j["target"]) ** (e["layer"] / j["depth"])) / 2)
                < 2e-14
            )
    for m in arms:
        x = read(raw(k, m))
        out = [x["entered"]] + [c["output"] for c in x["calls"] if "output" in c]
        assert len(out) == sum(m in r for r in sc["rows"])
        if snapshots:
            for i, h in enumerate(out):
                assert digest(load(snapshot(k, m, i))) == h
        if m not in ("lift", "local"):
            assert x["entered"] == x["input"]
        if x["stop"] == "complete":
            assert len(out) == len(sc["rows"])
    return len(sc["rows"])


def csv(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip", low_memory=False)


def verify_tables():
    for name in ("", "economy"):
        S = csv(name or "summary")
        E = csv("economy_events" if name else "per_map")
        if not name:
            S = pd.concat([S, csv("ablation")])
        C = csv("economy_completion" if name else "completion")
        assert len(S) == len(C)
        assert np.max(np.abs(E["norm"].dropna() - 1)) < 1e-7 and E["skew"].max() < 2e-6
        assert E.branch_overlap.min() > 0
        counts = 0
        for (k, m), g in E.groupby(["run", "method"]):
            counts += 1
            s = S[(S.run == k) & (S.method == m)].iloc[0]
            c = C[(C.run == k) & (C.method == m)].iloc[0]
            assert s.graded == c.graded == c.accepted == len(g) - 1
            assert (
                s.peak == g.raw.max() and s.guarded == g.upper.max() and s.final == g.raw.iloc[-1]
            )
            assert (s.status == "pass") == bool(s.complete and s.guarded < 0.01)
            assert s.complete == (c.solver == c.observer == "complete")
            assert np.abs(g.upper - g.raw - g.radius - 2e-6).max() < 2e-15
            assert np.array_equal(g.prefix == "pass", (g.upper < 0.01).cummin())
            assert c.charged_wall >= g.wall.max() and c.charged_cpu >= g.cpu.max()
            for f in ("4", "6", "actual"):
                if pd.isna(s["band" + f]):
                    continue
                u = g[g.j >= 0]
                x = u[f if f == "actual" else "L" + f]
                e = u["e" + f]
                assert ((x + e) >= 0).all()
                b = (
                    "small"
                    if (x + e).max() <= 1e-4
                    else "large"
                    if (x - e).max() >= 0.1
                    else "middle"
                    if (x - e).max() > 1e-4 and (x + e).max() < 0.1
                    else "uncertain"
                )
                assert b == s["band" + f]
        assert counts == len(S)
        print(
            name or "primary",
            counts,
            "arms",
            len(E),
            "observations. Max norm shift and adjoint defect",
            np.max(np.abs(E.norm - 1)),
            E["skew"].max(),
        )


def decision():
    S = csv("summary")
    assert len(S) == len(ARMS) * len(JOBS)
    e = csv("economy")
    add = e[e.tag == "seed"].copy()
    add["method"] = "seed"
    add["run"] = add.parent
    extra = e[e.tag == "transfer"]
    T = pd.concat([S, add, extra])
    assert len(T) == 6 * (len(JOBS) + len(NEW))
    d = T.set_index(["method", "run"])
    assert d.index.is_unique
    tests = []
    for m, control in (
        ("local", "lift"),
        ("projected", "siip"),
        ("seed", "siip"),
        ("projected", "depth"),
        ("seed", "depth"),
    ):
        for k in list(JOBS) + list(NEW):
            old = d.loc[(control, k)]
            new = d.loc[(m, k)]
            tests.append(
                dict(
                    run=k,
                    method=m,
                    control=control,
                    development=int(k in DEV),
                    extended=int(k in NEW),
                    previously=old.status,
                    now=new.status,
                    prefix_old=old.last_pass,
                    prefix_new=new.last_pass,
                    peak_old=old.peak,
                    peak_new=new.peak,
                    lower_and_longer=int(
                        old.complete
                        and new.complete
                        and old.status == "miss"
                        and new.peak < old.peak
                        and new.last_pass > old.last_pass
                    ),
                    lost=int(old.status == "pass" and new.status != "pass"),
                    gained=int(new.status == "pass" and old.status == "miss"),
                )
            )
    write("transitions.csv", tests)
    for m in ARMS + ["seed"]:
        t = d.loc[m].loc[list(JOBS)]
        print(
            m,
            t.status.value_counts().to_dict(),
            "regression",
            (t.loc[RETEST].status == "pass").sum(),
            "/15",
        )
    for m in ("local", "projected", "seed"):
        t = [
            r
            for r in tests
            if r["method"] == m
            and r["control"] != "depth"
            and not r["development"]
            and not r["extended"]
        ]
        print(
            m,
            "lower and longer",
            sum(r["lower_and_longer"] for r in t),
            "new passes",
            sum(r["gained"] for r in t),
            "prior passes lost or stopped",
            [r["run"] for r in t if r["lost"]],
        )
    assert (d.loc["depth"].loc[RETEST].status == "pass").sum() == 12


def main():
    assert read(HERE / "plan.json")["jobs"] == JOBS
    cfg = manifest()
    if "--record" in sys.argv:
        save(OUT / "environment.json", cfg)
    else:
        pub = read(HERE / "environment.json")
        for f in ["files", "archived_dependencies", "inputs", "lift", "siip", "reviewed"]:
            assert pub[f] == cfg[f], f
    live = "--snapshots" in sys.argv
    for k, j in {**JOBS, **NEW}.items():
        verify_online(k, j, ARMS, live)
        ref = origin(k, j)
        if ref != k:
            verify_online(ref, j, ["projected"], live)
    for k, base, tag, m, _ in variants():
        verify_online(k, JOBS[base], [m], live)
    verify_tables()
    decision()


if __name__ == "__main__":
    main()
