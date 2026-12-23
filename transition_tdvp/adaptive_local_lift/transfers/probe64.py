"""Fourteen gains at 64 sites. Independent trials and a shared offline reference."""

from dataclasses import asdict
import argparse
from time import perf_counter
import os, json, sys
from pathlib import Path
import numpy as np

from . import channels, observer, run
from .. import solver, refined
from ...adaptive_spatial_siip.crossing import save
from ...adaptive_spatial_siip.transfer_scale import export_pair, mpo, distance

N = 14
ARM = ("old", "new", "revised")
CASE = run.tr.grid()[18]
HERE = Path(__file__).resolve().parent


def simulate(arm, cache):
    y, times, g, setup = run.tr.scale_input(CASE)
    stamp = perf_counter()
    m = mpo([a.copy() for a in y])
    m.move_center(0)
    if arm == "old":
        z = channels.Original(m, 4, 6, 32)
    else:
        mod = refined if arm == "revised" else solver
        z = mod.Adaptive(CASE.n, policy=mod.Policy(), y=m)
    events = channels.sequence(CASE, times[1] - times[0])
    rows = []
    spent = perf_counter() - stamp
    for i, e in enumerate(events[:N]):
        if spent >= run.tr.budget(CASE):
            break
        assert run.tr.rss() < 2048
        stamp = perf_counter()
        with run.tr.candidate_only():
            info = channels.dispatch(z, e, 32)
        spent += perf_counter() - stamp
        state = run.inputs(z.y.tensors)
        np.savez(cache / f"{arm}_{i}.npz", *z.y.tensors)
        rows.append(
            dict(i=i, j=e.j, h=e.h, elapsed=spent, state=state, bond=z.y.bond_dimension(), **info)
        )
    result = dict(
        arm=arm,
        case=asdict(CASE),
        input=run.inputs(y, g),
        setup=setup,
        bill=z.bill(),
        rows=rows,
        solver_s=spent,
        rss=run.tr.rss(),
        history=getattr(z, "history", []),
    )
    (cache / (arm + ".json")).write_text(json.dumps(result, default=run.tr.encoding))
    print(arm, spent, len(rows), flush=True)


def score(cache):
    runs = [json.loads((cache / (arm + ".json")).read_text()) for arm in ARM]
    physical = observer.Prefix(CASE)
    t = CASE.clocks()
    for i, event in enumerate(channels.sequence(CASE, t[1] - t[0])[:N]):
        stamp = perf_counter()
        physical.advance(event)
        root, radius = export_pair(physical.q, CASE.ref)
        shared = perf_counter() - stamp
        for data in runs:
            if len(data["rows"]) <= i:
                continue
            row = data["rows"][i]
            start = perf_counter()
            with np.load(cache / f"{data['arm']}_{i}.npz") as fp:
                y = [fp[f"arr_{j}"] for j in range(CASE.n)]
            assert run.inputs(y) == row["state"]
            e = distance(mpo(y), root)
            row.update(error=e, radius=radius, shared_s=shared, score_s=perf_counter() - start)
            run.classify([row])
        print(
            "gain",
            i + 1,
            [(d["arm"], round(d["rows"][i]["upper"], 7)) for d in runs if len(d["rows"]) > i],
            flush=True,
        )
    assert run.tr.rss() < 2048
    (HERE / "probe64.json").write_text(
        json.dumps(
            dict(data=runs, rss=run.tr.rss()),
            default=run.tr.encoding,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    save(HERE / "probe64.csv", [dict(arm=d["arm"], **r) for d in runs for r in d["rows"]])


def audit():
    obj = json.loads((HERE / "probe64.json").read_text())
    assert obj["rss"] < 2048
    from .audit import verify_prefix
    from ...rank_controlled_siip.audit import gz

    assert [d["arm"] for d in obj["data"]] == list(ARM)
    for d in obj["data"]:
        assert (
            d["case"] == asdict(CASE)
            and d["rss"] < 2048
            and d["bill"]["max_unitary_defect"] < 1.0e-8
        )
        assert d["bill"]["max_fit"] < CASE.n and len(d["rows"]) <= N
        full = gz(HERE / "data" / d["arm"] / "scale_18.json.gz")
        assert full["fingerprint"] == d["input"]
        for i, r in enumerate(d["rows"]):
            assert r["i"] == i and r["j"] == i and r["radius"] >= 0
            verify_prefix(r)
            if i < len(full["prefix"]):
                assert r["state"] == full["prefix"][i]["state"]
            if d["arm"] != "old":
                h = d["history"][i]
                assert (
                    h["r"] <= 6
                    and max(q["off"] + q["r"] for q in h["queries"])
                    - min(q["off"] for q in h["queries"])
                    == h["r"]
                )
        print(
            d["arm"],
            "64 gain first loss",
            next((r["i"] + 1 for r in d["rows"] if r["lower"] >= 0.01), None),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=[*ARM, "score"])
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    assert all(os.environ[k] == "1" for k in run.tr.THREADS)
    sys.addaudithook(run.tr.ban_archives)
    if a.arm == "score":
        score(a.cache)
    else:
        simulate(a.arm, a.cache)
