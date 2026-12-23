"""Offline interventions after validation. Replay from identical numerical inputs."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json, gzip
import numpy as np

from ..solver import Adaptive, Policy
from . import run, historical, observer, channels
from ...adaptive_spatial_siip.crossing import save
from ...adaptive_spatial_siip.transfer import _contract

HERE = Path(__file__).parent
CASES = {"historical_00": (9, 11), "scale_08": (7, 8)}


def branch(name, start, end):
    path = HERE / "data" / "new" / (name + ".json.gz")
    with gzip.open(path) as fp:
        original = json.load(fp)
    c = historical.CASE if name.startswith("hist") else run.tr.grid()[8]
    y, times, g, _ = historical.supply(c) if c == historical.CASE else run.tr.scale_input(c)
    assert run.inputs(y, g) == original["fingerprint"] and times == original["clocks"]
    z = run.transfer.mpo([a.copy() for a in y])
    z.move_center(0)
    base = Adaptive(c.n, y=z)
    target = observer.Prefix(c)
    rows = []
    k = 0
    for step, (u, t) in enumerate(zip(times, times[1:]), 1):
        if step > end:
            break
        if step == start + 1:
            common = run.inputs(base.y.tensors)
            assert original["check"][start]["state"] == common
            variants = {}
            for label, opts in [
                ("repeat", {}),
                ("tight", dict(cut=0.0)),
                ("fixed", dict(fixed=True)),
                ("both", dict(cut=0.0, fixed=True)),
            ]:
                variant = base.duplicate()
                variant.p = replace(Policy(), **opts)
                variants[label] = variant
        for i, event in enumerate(channels.sequence(c, t - u)):
            target.advance(event)
            if step <= start:
                channels.dispatch(base, event, base.p.cap)
                assert run.inputs(base.y.tensors) == original["prefix"][k]["state"]
            else:
                z = observer.complement(target.rho)
                for label, solver in variants.items():
                    stamp = perf_counter()
                    info = channels.dispatch(solver, event, solver.p.cap)
                    elapsed = perf_counter() - stamp
                    err = np.linalg.norm(_contract(solver.y.tensors) - z)
                    if label == "repeat":
                        assert run.inputs(solver.y.tensors) == original["prefix"][k]["state"]
                        assert abs(err - original["prefix"][k]["error"]) < 1e-11
                    rows.append(
                        dict(
                            case=name,
                            arm=label,
                            input=common,
                            t0=times[start],
                            t=t,
                            step=step,
                            i=i,
                            w=info["w"],
                            r=solver.history[-1]["chosen_r"],
                            cut=info["cut"],
                            rank=solver.y.bond_dimension(),
                            signed=err,
                            upper=err + run.tr.GUARD,
                            seconds=elapsed,
                        )
                    )
            k += 1
    return rows


def audit():
    import csv

    with (HERE / "diagnose.csv").open() as f:
        rows = list(csv.DictReader(f))
    for name, (start, end) in CASES.items():
        with gzip.open(HERE / "data" / "new" / (name + ".json.gz")) as f:
            record = json.load(f)
        selected = [p for p in record["prefix"] if start < p["step"] <= end]
        for arm in ("repeat", "tight", "fixed", "both"):
            data = [r for r in rows if r["case"] == name and r["arm"] == arm]
            assert len(data) == len(selected)
            for p, r in zip(selected, data):
                assert r["input"] == record["check"][start]["state"]
                assert (
                    int(r["step"]) == p["step"]
                    and int(r["i"]) == p["i"]
                    and float(r["t"]) == p["t"]
                )
                assert float(r["signed"]) + run.tr.GUARD == float(r["upper"])
                if arm == "repeat":
                    assert abs(float(r["upper"]) - p["upper"]) < 1e-11
                if arm in ("fixed", "both"):
                    assert (int(r["w"]), int(r["r"])) == (4, 6)
            print(name, arm, max(float(r["upper"]) for r in data), float(data[-1]["upper"]))


if __name__ == "__main__":
    save(HERE / "diagnose.csv", [r for name, args in CASES.items() for r in branch(name, *args)])
    audit()
