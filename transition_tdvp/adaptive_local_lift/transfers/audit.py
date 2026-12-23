"""Audit raw transfers and rebuild the score table. Use the candidate checkout."""

from dataclasses import asdict
from pathlib import Path
import json
import csv
from collections import Counter
from ...adaptive_spatial_siip.crossing import save
from ...rank_controlled_siip import audit as previous
from ...compact_siip import ranked
from . import channels, historical, run

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = run.ROOT


def verify_hashes(d):
    for key, val in d["hashes"].items():
        p = (ROOT / key).resolve()
        assert p.is_relative_to(ROOT) and p.suffix == ".py"
        assert run.digest(p) == val, key


def verify_prefix(row):
    assert min(row["error"], row["radius"]) >= 0
    prev = (row["upper"], row["lower"], row["result"])
    run.classify([row])
    assert (row["upper"], row["lower"], row["result"]) == prev
    assert len(bytes.fromhex(row["state"])) == 32 and row["bond"] >= 1


def lift(d, c, clocks, arm):
    bill = d["bill"]
    opts = d["policy"]
    assert d["clocks"] == clocks and d["method"] == arm and d["case"] == asdict(c)
    assert d["factor"] == 1 and d["budget"] == run.tr.budget(c)
    assert d["rss"] < 2048 and 0 < d["seconds"] <= d["total"] and d["observation"] > 0
    assert d["setup"]["conversion_error"] < 1.0e-12
    assert (
        abs(
            d["total"]
            - d["seconds"]
            - sum(d["setup"][k] for k in ("prepare_s", "conversion_s", "generator_s"))
        )
        < 1.0e-8
    )
    assert (
        bill["max_fit"] < c.n
        and bill["max_width"] <= bill["max_fit"]
        and bill["max_unitary_defect"] < 1.0e-8
    )
    if arm in ("new", "revised"):
        if arm == "revised":
            from .. import refined as solver
            from . import revision

            if d["status"] == "first interval":
                assert d["idx"] in revision.FIRST and len(d["check"]) == 2
            if d["status"] == "eight channels":
                assert (
                    d["idx"] in revision.LEADING and len(d["prefix"]) == 8 and len(d["check"]) == 1
                )
        else:
            from .. import solver

        assert opts == asdict(solver.Policy()) and len(d["history"]) == len(d["prefix"])
        assert d["hashes"][str(Path(solver.__file__).resolve().relative_to(ROOT))] == run.digest(
            solver.__file__
        )
    else:
        assert not d["history"]
        assert opts == dict(w=4, r=min(c.n - 1, 6), cap=4 if arm == "old4" else 32)
    check = d["check"]
    rows = d["prefix"]
    assert [x["t"] for x in check] == clocks[: len(check)] and d["submitted"]["t"] == clocks[0]
    assert abs(check[0]["error"] - d["submitted"]["error"]) < 1e-7
    assert check[0]["radius"] == d["submitted"]["radius"]
    for x in [d["submitted"], *check, *rows]:
        verify_prefix(x)
    passed_to = clocks[0] if max(check[0]["upper"], d["submitted"]["upper"]) < 0.01 else None
    k = completed = 0
    for step, (u, t) in enumerate(zip(clocks, clocks[1:]), 1):
        terms = channels.sequence(c, t - u)
        for i, term in enumerate(terms):
            if k >= len(rows):
                break
            x = rows[k]
            assert (x["step"], x["i"], x["t"], x["j"], x["h"]) == (step, i, t, term.j, term.h)
            route, local = channels.route(c.n, term)
            assert x["route_swaps"] == 2 * len(route)
            assert 0 <= x["left"] <= local.j and local.j + local.d <= x["left"] + x["w"] <= c.n
            assert x["w"] <= opts["w"] and min(x["cut"], x["route_cut"]) >= 0
            assert x["drift"] < 1e-8 and (not k or rows[k - 1]["elapsed"] <= x["elapsed"])
            if arm in ("new", "revised"):
                h = d["history"][k]
                assert h["j"] == local.j and h["d"] == local.d
                if arm == "revised":
                    assert -1.0e-9 <= h["impurity"] <= 1
                    wide = (
                        h["impurity"] > opts["impurity"]
                        and min(c.n - 1, opts["r"]) >= opts["w"] + 2
                    )
                    assert wide == h["wide"]
                    if wide:
                        assert (
                            len(h["queries"]) == 1
                            and h["width"] == opts["w"]
                            and h["r"] == opts["r"]
                        )
                assert h["width"] == x["w"] and h["left"] == x["left"] and h["cut"] == x["cut"]
                lo = c.n
                hi = 0
                for q in h["queries"]:
                    off, left, w, r = (q[a] for a in ("off", "left", "w", "r"))
                    assert (
                        0 <= off <= left <= local.j
                        and local.j + local.d <= left + w <= off + r <= c.n
                    )
                    assert w <= opts["w"] and r <= opts["r"] and q["defect"] < 1e-8
                    lo = min(lo, off)
                    hi = max(hi, off + r)
                assert 0 < hi - lo == h["r"] <= bill["max_fit"] < c.n
            k += 1
        else:
            completed += 1
            assert check[step]["state"] == x["state"]
            if c.family == "S120":
                assert abs(check[step]["error"] - x["error"]) < 1e-6
            if (
                passed_to == u
                and check[step]["upper"] < 0.01
                and max(p["upper"] for p in rows[k - len(terms) : k]) < 0.01
            ):
                passed_to = t
            continue
        break
    assert completed + 1 == len(check) and k == len(rows)
    assert (len(check) == len(clocks)) == (d["status"] == "complete")
    if d["status"] == "budget":
        assert d["seconds"] >= d["budget"]
    all_rows = [d["submitted"], *check, *rows]
    worst = max(all_rows, key=lambda x: x["upper"])
    outcome = (
        "loss"
        if any(x["lower"] >= 0.01 for x in all_rows)
        else "inconclusive"
        if worst["upper"] >= 0.01
        else "pass"
        if len(check) == len(clocks)
        else d["status"]
    )
    assert (passed_to == clocks[-1]) == (outcome == "pass")
    return dict(
        input=d["fingerprint"],
        status=d["status"],
        outcome=outcome,
        reach=check[-1]["t"],
        through=passed_to,
        clock=max(x["upper"] for x in check),
        prefix=max((x["upper"] for x in rows), default=""),
        peak_raw=max(x["error"] for x in all_rows),
        worst_t=worst["t"],
        worst_i=worst.get("i", ""),
        radius=worst["radius"],
        upper=worst["upper"],
        time=d["total"],
        observer=d["observation"],
        rss=d["rss"],
        budget=d["budget"],
        w=max([x["w"] for x in rows] + [q["w"] for h in d["history"] for q in h["queries"]]),
        r=bill["max_fit"],
        gates=len(rows),
        routing=sum(x["route_swaps"] for x in rows),
        cut=sum(x["cut"] + x["route_cut"] for x in rows),
        wide=sum(h.get("wide", 0) for h in d["history"]) if arm == "revised" else "",
        first_loss=next((x["step"] for x in rows if x["lower"] >= 0.01), ""),
        first_channel=next((x["i"] for x in rows if x["lower"] >= 0.01), ""),
        largest_lower=max(r["lower"] for r in all_rows),
        bond=max(x["bond"] for x in all_rows),
        defect=bill["max_unitary_defect"],
    )


def siip(d, c, clocks, name):
    assert d["policy"] == asdict(ranked.Policy())
    previous.sources(d["hashes"], ranked)
    spec = dict(clocks=clocks, end=c.end, n=c.n, seconds=run.tr.budget(c))
    if name != "historical_00":
        group, idx = name.split("_")
        assert d["spec"] == run.tr.predeclared()[group][int(idx)]
        assert d["driver"] == run.digest(previous.transfer.__file__)
    r = previous.check_transfer(d, spec, ranked)
    last = None
    for x in d["rows"]:
        if x["upper"] >= 0.01:
            break
        if x["checkpoint"]:
            last = x["t"]
    result = "pass" if r["passed"] else r["status"] if r["status"] != "complete" else "loss"
    return dict(
        input=d["info"]["input_hash"],
        status=r["status"],
        outcome=result,
        reach=r["reached"],
        through=last,
        clock=max(x["upper"] for x in d["rows"] if x["checkpoint"]),
        peak_raw=r["raw"],
        worst_t=r["worst"],
        radius=r["radius"],
        upper=r["upper"],
        time=r["time"],
        observer=r["observer_s"],
        rss=r["rss"],
        budget=r["budget"],
        bond=r["stored"],
    )


def audit(data=DATA, partial=False):
    if not __debug__:
        raise RuntimeError("assertions required")
    previous.freeze()
    from . import revision

    probes = []
    for line in (HERE / "transfer.sha256").read_text().splitlines():
        h, path = line.split()
        assert h == run.digest(ROOT / path)
    rows = []
    for group, cases in [
        ("direct", run.tr.direct_grid()),
        ("scale", run.tr.grid()),
        ("historical", [historical.CASE]),
    ]:
        for i, c in enumerate(cases):
            name = f"{group}_{i:02d}"
            clocks = (
                historical.supply(c)[1]
                if group == "historical"
                else run.tr.predeclared()[group][i]["clocks"]
            )
            identities = set()
            for arm in (
                ["ranked", "old4", "old", "new", "revised"]
                if group == "historical"
                else ["ranked", "old", "new", "revised"]
            ):
                path = data / arm / (name + ".json.gz")
                if partial and not path.exists():
                    continue
                d = previous.gz(path)
                verify_hashes(d)
                obs = siip(d, c, clocks, name) if arm == "ranked" else lift(d, c, clocks, arm)
                if arm == "revised" and group == "scale" and i in revision.FIRST + (17,):
                    full = data / "extra" / arm / path.name
                    if not partial or full.exists():
                        longer = previous.gz(full)
                        verify_hashes(longer)
                        assert longer["fingerprint"] == d["fingerprint"]
                        assert [p["state"] for p in d["prefix"]] == [
                            p["state"] for p in longer["prefix"][: len(d["prefix"])]
                        ]
                        probes.append(dict(name=name, method=arm, **obs))
                        obs = lift(longer, c, clocks, arm)
                if arm == "revised" and name == "scale_18" and not partial:
                    probes.append(dict(name=name, method=arm, **obs))
                    trial = json.loads((HERE / "probe64.json").read_text())["data"][-1]
                    assert trial["arm"] == arm and trial["input"] == d["fingerprint"]
                    assert trial["case"] == d["case"] and len(trial["rows"]) == 14
                    # The 14-gain replay is a separate experiment from time 4,
                    # including its own state preparation and timed operations.
                    score = sum(x["shared_s"] + x["score_s"] for x in trial["rows"])
                    with (HERE / "norms.csv").open() as f:
                        drift = {x["state"]: float(x["drift"]) for x in csv.DictReader(f)}
                    rows14 = [
                        dict(step=1, t=clocks[1], drift=drift[x["state"]], **x)
                        for x in trial["rows"]
                    ]
                    total = trial["solver_s"] + sum(
                        trial["setup"][k] for k in ("generator_s", "prepare_s", "conversion_s")
                    )
                    extra = dict(
                        d,
                        status="fourteen channels",
                        history=trial["history"],
                        prefix=rows14,
                        setup=trial["setup"],
                        total=total,
                        seconds=trial["solver_s"],
                        bill=trial["bill"],
                        observation=score + trial["setup"]["observer_s"],
                        rss=trial["rss"],
                    )
                    obs = lift(extra, c, clocks, arm)
                identities.add(obs["input"])
                rows.append(
                    dict(
                        name=name,
                        family=c.family,
                        n=c.n,
                        prep=c.prep,
                        gamma=c.gamma,
                        method=arm,
                        **obs,
                    )
                )
            assert len(identities) <= 1
    if not partial:
        assert len({x["input"] for x in rows if x["name"] in ("scale_15", "scale_16")}) == 1
        from . import diagnose, probe64

        probe64.audit()

        diagnose.audit()
        save(HERE / "probes.csv", probes)
        save(HERE / "results.csv", rows)
    print(Counter((x["method"], x["name"].split("_")[0], x["outcome"]) for x in rows))
    return rows


if __name__ == "__main__":
    audit()
