"""Integrity and pass decisions on the new tables. No legacy archive reads."""

from collections import defaultdict
import csv
from pathlib import Path
import math
import numpy as np
from .study import save
from .model import TIMES, TC

HERE = Path(__file__).parent
GUARD = 2.0e-6


def read(name):
    def convert(x):
        if x in ("True", "False"):
            return x == "True"
        try:
            z = float(x)
        except ValueError:
            return x
        assert math.isfinite(z), name
        return z

    with (HERE / (name + ".csv")).open() as f:
        return [{k: convert(v) for k, v in r.items() if v} for r in csv.DictReader(f)]


def index(rows, *fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[f] for f in fields)].append(row)
    return out


def check_evolution():
    allruns = []
    for study in ["primary", "paired", "baseline", "ablation", "scale"]:
        runs = read("siip_data/" + study)
        rows = read("siip_data/" + study + "_endpoints")
        cols = ["n", "V", "method", "trial", "phase"]

        def key(r):
            return tuple(r[c] for c in cols) + (r["t"] if r["phase"] == "B" else 0.0,)

        groups = defaultdict(list)
        for r in rows:
            groups[key(r)].append(r)
        for r in runs:
            g = groups.pop(key(r))
            assert r["peak"] == max(x["error"] for x in g)
            assert r["final"] == g[-1]["error"]
            assert r["success"] == (r["peak"] + GUARD < 0.01)
            assert r["common_peak"] == max(x["error"] for x in g if x["anchor"])
            assert r["missed"] <= r["forces"] and r["forces"] >= 4 * r["steps"]
            if study in ("primary", "paired", "scale"):
                assert r["success"]
            if study == "paired":
                # Independent copies have squared overlap, not twice the error.
                e = r["peak"]
                assert np.sqrt(2 * e * e - e**4 / 2) + 2 * GUARD < 0.01
            if r["phase"] == "A":
                assert g[0]["t"] == 0.0 and g[-1]["t"] == r["t"]
                assert len(g) == r["steps"] + 2 and g[1]["t"] == r["h"]
                assert set(TIMES) <= {x["t"] for x in g}
                assert all(x["t"] < y["t"] for x, y in zip(g, g[1:]))
            else:
                m = int(r["n"]) // 2
                assert g[-1]["anchor"] and g[-1]["u"] == r["u_final"]
                actual = g[:-1]
                assert len(actual) == r["steps"] + m * int(r["t"] > TC)
                layers = index(actual, "layer")
                assert len(layers) == m
                for j in range(m):
                    seq = layers[(j,)]
                    assert seq[-1]["u"] == r["u_final"]
                    assert sum(x["det"] for x in seq) == int(r["t"] > TC)
                assert sum(s[-1]["calls"] for s in layers.values()) == r["forces"]
                assert r["finite_exposure_error"] < GUARD
        assert not groups
        print(study, len(runs), "runs", len(rows), "endpoints")
        allruns.extend(runs)
    cases = index(allruns, "n", "V", "method", "trial")
    assert len(cases) == 46
    compact = []
    for (n, V, method, trial), case in cases.items():
        a, *bath = case
        if method in ("active", "guarded", "coarse", "scale"):
            assert [r["t"] for r in bath] == TIMES
            peak = max(r["peak"] for r in case)
            compact.append(
                dict(
                    n=n,
                    V=V,
                    method=method,
                    trial=trial,
                    peak=peak,
                    passed=peak + GUARD < 0.01,
                    common=max(r["common_peak"] for r in case),
                    spin_peak=a["peak"],
                    time=a["standalone"] + sum(r["layer_s"] for r in bath),
                    setup=a["setup"],
                    opening=a["opening"],
                    spin=a["standalone"],
                    reconstruct=sum(r["layer_s"] for r in bath),
                    observer=sum(r["observer"] for r in case),
                    bond=a["bond"],
                    maxdim=max(r["maxdim"] for r in case),
                    **{
                        k: sum(r[k] for r in case)
                        for k in ("steps", "forces", "missed", "rejects", "rhs", "solve")
                    },
                )
            )
            # Callback times stop before the integrator returns its final counters.
            assert bath[-1]["spin_s"] <= a["standalone"] + 1.0e-10
            assert (
                abs(bath[-1]["amortized"] - bath[-1]["spin_s"] - compact[-1]["reconstruct"])
                < 1.0e-7
            )
    save("aggregate", compact)
    prices = index(read("siip_data/alternating"), "n", "V", "method")
    assert len(prices) == 8 and all(len(g) == 3 for g in prices.values())
    profile = read("siip_data/profile")
    endpoints = index(read("siip_data/profile_endpoints"), "n", "V", "method", "trial")
    assert len(profile) == 36
    for r in profile:
        g = endpoints.pop(tuple(r[k] for k in ("n", "V", "method", "trial")))
        assert len(g) == r["steps"] + 1 and g[-1]["t"] == 1.2
        assert max(x["error"] for x in g) == r["peak"]
    assert not endpoints


def check_bridge():
    w = read("bridge_data/windows")
    probes = read("bridge_data/probes")
    failures = read("bridge_data/failed")
    fields = ["n", "V", "phase", "t", "mode", "h", "trial"]
    groups = index(read("bridge_data/exposures"), *fields)
    for r in w:
        assert abs(r["ci"] - r["co"] - r["loss"]) < 1.0e-9
        assert r.get("lower", 0) <= r["optimum"] + GUARD
        assert r["optimum"] ** 2 <= r["loss"] + GUARD
        if r["phase"] == "B" and r["t"] == TC:
            assert abs(r["loss"] - 0.34776713) < 1.0e-7 and abs(r["optimum"] - 0.33740104) < 1.0e-7
    attempts = 0
    for r in probes:
        if r["method"] == "lift":
            if r["mode"] == "isolated":
                assert r["gap"] >= -GUARD
            assert r["unitary"] < 1.0e-8 and r["norm_drift"] < 1.0e-8
            continue
        g = groups.pop(tuple(r[f] for f in fields))
        assert g[0]["u"] == 0 and g[-1]["u"] == 0.125
        assert len(g) == r["steps"] + 2
        assert r["peak"] == max(x["error"] for x in g)
        if r["h"]:
            assert r["steps"] > 0 and r["forces"] >= 4 * r["steps"] and g[1]["u"] == r["h"]
            assert r["peak"] + 2 * GUARD < 0.01
        else:
            attempts += 1
    assert not groups and attempts + len(failures) == 16
    assert all(r["h"] == 0.0 for r in failures)
    for n in (5, 7):
        for v in (0.0, 0.5):
            for time in (0.001, TC):
                subset = [
                    r
                    for r in probes
                    if r["n"] == n
                    and r["V"] == v
                    and r["phase"] == "B"
                    and r["t"] == time
                    and r["width"] == 4
                ]
                for mode in ("own", "isolated"):
                    assert sum(r["mode"] == mode and r.get("h") == 0.001 for r in subset) == 3
                for mode in ("local", "full", "isolated"):
                    assert sum(r["mode"] == mode and r.get("halo") == 1 for r in subset) == 3
    print(len(w), "windows", len(probes), "probes", len(failures), "no-opening exceptions")


if __name__ == "__main__":
    check_evolution()
    check_bridge()
