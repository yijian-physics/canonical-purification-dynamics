"""Join immutable solver traces with independent evidence, at original map indices."""

import csv, gzip, io, sys
from collections import defaultdict
from statistics import median
from functools import lru_cache
from .common import DATA, read, parse, sha, schedule
from .run import PLAN, code, path, grade, ident, digest


def table(f, rows, check=False):
    s = io.StringIO()
    w = csv.DictWriter(
        s, fieldnames=list(dict.fromkeys(k for a in rows for k in a)), lineterminator="\n"
    )
    w.writeheader()
    w.writerows(rows)
    buf = s.getvalue().encode()
    out = DATA / f
    if check:
        raw = out.read_bytes()
        assert (gzip.decompress(raw) if f.endswith(".gz") else raw) == buf, f
    else:
        out.write_bytes(gzip.compress(buf, 6, mtime=0) if f.endswith(".gz") else buf)
    print(f, len(rows))


def tab(name):
    p = DATA / name
    with gzip.open(p, "rt") if name.endswith(".gz") else p.open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def observer(c):
    f = DATA / ("refs" if parse(c)[1] <= 12 else "large") / (c + ".json.gz")
    return read(f)["rows"], sha(f)


def primary(c):
    return "L5" if c[0] == "A" else "L6"


def lossbin(x):
    return None if x is None else "small" if x <= 1e-4 else "large" if x >= 0.1 else "intermediate"


def cmi(c):
    model, n, j, h = parse(c)
    ref = observer(c)[0]
    step = n if model == "A" else n // 2
    rows = []
    for l in range(1, 21):
        r = ref[1 + (l - 1) * step : 1 + l * step]
        q = dict(
            case=c,
            model=model,
            n=n,
            J=j,
            eta=h,
            layer=l,
            maps=step,
            covered=len(r),
            primary=primary(c),
        )
        for k in ["L3", "L4", "L5", "L5r", "L6"]:
            losses = [a[k] for a in r if a.get(k) is not None]
            q[k] = max(losses, default=None)
            for b in ("small", "intermediate", "large"):
                q[k + "_" + b] = sum(lossbin(x) == b for x in losses)
        rows.append(q)
    return rows


def top(rows, k):
    return max((a[k] for a in rows if a.get(k) is not None), default=None)


def total(rows, k):
    return sum(a.get(k, 0) for a in rows)


def headline(t):
    c, k, _ = ident(t)
    return parse(c)[1] <= 10 and c.endswith("0") and k != "R"


def process(t, plan, serial=False):
    c, k, rep = ident(t)
    model, n, j, h = parse(c)
    spec = plan["specs"][c]
    a = spec["sites"]
    ev = schedule(n, a)
    root = DATA / "serial" if serial else DATA
    trace = root / "runs" / path(t).name
    hist = read(trace)
    sc = read(root / "scores" / grade(t).name)
    assert hist["tag"] == sc["tag"] == t
    obs, refhash = observer(c)
    assert (
        spec["schedule"] == hist["schedule"] == digest(model, n)
        and hist["source"] == spec["source"]
    )
    assert hist["plan"] == sha(PLAN) and hist["start"] >= plan["start_ns"]
    assert sc["reference"] == refhash and sc["trace"] == sha(trace)
    assert len(hist["calls"]) == len(sc["states"]) - 1 == hist["outputs"] + 1
    assert hist["status"] != "complete" or hist["outputs"] == spec["maps"]
    records = []
    summary = []
    info = dict(case=c, model=model, n=n, J=j, eta=h, policy=k, rep=rep, tag=t, serial=int(serial))
    for i, z in enumerate(sc["states"], -1):
        assert i == z["m"]
        u = hist["calls"][i] if i >= 0 else {}
        b = obs[max(i, 0)] if i < len(obs) else None
        assert bool(b) == (z["point"] != "ungraded")
        if b:
            assert b["m"] == max(i, 0)
            assert z["upper"] == z["raw"] + b["radius"] + plan["guard"]
            label = "pass" if z["upper"] < 0.01 else "miss" if z["lower"] >= 0.01 else "uncertain"
            assert z["point"] == label and abs(z["parity"] - b["parity"]) == z["parity_error"]
        if i > 0:
            layer, sites = ev[i - 1]
            assert (
                u["layer"] == layer
                and u["m"] == i
                and u["j"] == sites[0]
                and u["seam"] == (sites[-1] < sites[0])
            )
            if b:
                assert b["j"] == sites[0] and b["layer"] == layer
            if k != "S":
                conf = plan["options"][str(a)][k]
                assert u["width"] == conf["w"] and u["query"] == conf["w"] + 2 < n
                assert u["left"] == (sites[0] - conf["before"]) % n
                assert u["unitarity"] < 1e-9 and u["discard"] <= conf["tol"] ** 2 * 1.00001
                if "compression" in z:
                    assert (
                        z["compression"] <= u["movement_bound"] + 1e-8 and z["gate_drift"] < 1e-10
                    )
        q = {
            **info,
            **{
                x: v
                for x, v in u.items()
                if x not in ("state", "kernels", "local_checks", "status", "compression")
            },
            **z,
        }
        q["parity_law"] = obs[0]["parity"] * 2.0 ** (-max(0, i))
        q["parity_law_gap"] = abs(z["parity"] - q["parity_law"])
        q["projected_shift"] = u.get("compression")
        if b:
            for field in ("L3", "L4", "L5", "L5r", "L6", "omitted"):
                q[field] = b.get(field)
            q["Lprimary"] = b.get(primary(c))
            q["bin"] = lossbin(q["Lprimary"])
            if i > 0 and k != "S":
                q["Lactive"] = b.get("L5r" if k == "R" else "L" + str(u["width"]))
            q.update(exact_parity=b["parity"], exact_z0=b["z"][0])
        records.append(q)
    if hist["failure"]:
        assert hist["failure"]["m"] == len(records) - 1
    assert (
        abs(total(records, "wall") + (hist["failure"] or {}).get("wall", 0) - hist["wall"]) < 1e-5
    )
    for depth in plan["depths"]:
        requested = depth * n // a
        prefix = records[: requested + 2]
        last = prefix[-1]
        count = last["m"]
        fail = hist["failure"] if count < requested else None
        costs = prefix + ([fail] if fail else [])
        stop = (
            hist["status"]
            if count < requested
            or count == hist["outputs"] == requested
            and hist["failure"] is None
            and hist["status"] != "complete"
            else "complete"
        )
        first = next((x for x in prefix if x["point"] != "pass"), None)
        miss = next((x["m"] for x in prefix if x["point"] == "miss"), None)
        status = "stopped" if stop != "complete" else (first["point"] if first else "pass")
        x = [r for r in prefix if r["m"] > 0 and r["point"] != "ungraded"]
        seam = [r for r in costs if r.get("seam")]
        cpu = total(costs, "cpu")
        q = dict(
            **info,
            D=depth,
            requested=requested,
            outputs=count,
            graded=len(x),
            attempt=fail.get("m") if fail else None,
            reason=fail.get("error", fail.get("status")) if fail else None,
            stop=stop,
            status=status,
            first=first["m"] if first else None,
            miss=miss,
            accurate_through=max(0, first["m"] - 1) if first else count,
            peak=top(prefix, "upper"),
            peak_raw=top(prefix, "raw"),
            peak_map=max(prefix, key=lambda r: r.get("upper", -1))["m"],
            final=last.get("upper"),
            evaluated_peak=top(x, "upper"),
            omitted=last.get("omitted"),
            max_L=top(prefix, "Lprimary"),
            max_L4=top(prefix, "L4"),
            max_L6=top(prefix, "L6"),
            max_actual=top(prefix, "Lactive"),
            small=sum(a.get("bin") == "small" for a in x),
            intermediate=sum(a.get("bin") == "intermediate" for a in x),
            large=sum(a.get("bin") == "large" for a in x),
            parity=last["parity"],
            parity_error=top(prefix, "parity_error"),
            parity_law_gap=top(prefix, "parity_law_gap"),
            z0=last["z0"],
            z0_error=top(prefix, "z0_error"),
            cpu=cpu,
            wall=total(costs, "wall"),
            rss=top(costs, "rss"),
            map_cpu=cpu / count if stop == "complete" else None,
            layer_cpu=cpu / depth if stop == "complete" else None,
            seam_cpu=total(seam, "cpu"),
            seam_calls=len(seam),
            routing_cpu=total(costs, "routing_cpu"),
            swaps=total(costs, "swaps"),
            swap_discard=total(costs, "swap_discard"),
            max_discard=top(costs, "discard"),
            chi0=prefix[1]["chi"],
            chi_final=last["chi"],
            chi=top(prefix, "chi"),
            work=top(costs, "peak"),
            active=top(prefix, "width") if k != "S" else a,
            context=top(prefix, "query"),
            fit=top(prefix, "fit"),
            compression=top(prefix, "compression"),
            iterations=total(costs, "iterations"),
            matvecs=total(costs, "matvecs"),
            retries=total(costs, "retries"),
            max_res=top(costs, "max_res"),
        )
        summary.append(q)
    return records, summary


def run(check=False, partial=False):
    plan = read(PLAN)
    assert code() == plan["implementation"]
    records = []
    s = []
    cmirows = []
    timing = []
    failures = []
    groups = defaultdict(list)
    for c in plan["specs"]:
        if not partial or parse(c)[1] in (8, 10):
            cmirows.extend(cmi(c))
    concurrent = []
    for t in plan["jobs"]:
        if partial and not grade(t).exists():
            continue
        r, rows = process(t, plan)
        if headline(t) and not partial:
            concurrent.extend(rows)
            old = r
            r, rows = process(t, plan, True)
            assert len(old) == len(r)
            assert all(
                x["point"] == y["point"] and abs(x["raw"] - y["raw"]) < 1e-7 for x, y in zip(old, r)
            ), t
        records.extend(r)
        s.extend(rows)
        for x in rows:
            groups[x["case"], x["policy"], x["D"]].append(x)
        if rows[-1]["status"] != "pass":
            failures.append(rows[-1])
    for (c, k, d), v in groups.items():
        q = dict(
            case=c,
            policy=k,
            D=d,
            reps=len(v),
            status=v[0]["status"],
            passes=sum(a["status"] == "pass" for a in v),
            peak=max(a["peak"] for a in v),
            spread=max(a["peak"] for a in v) - min(a["peak"] for a in v),
        )
        for name in (
            "cpu",
            "wall",
            "rss",
            "map_cpu",
            "layer_cpu",
            "chi",
            "work",
            "seam_cpu",
            "routing_cpu",
        ):
            if all(a[name] is not None for a in v):
                z = [a[name] for a in v]
                q.update({name: median(z), name + "_min": min(z), name + "_max": max(z)})
        timing.append(q)
    if not partial:
        table("concurrent.csv", concurrent, check)
        m = {(r["case"], r["policy"], r["D"]): r for r in timing}
        pairs = []
        for (c, k, d), r in m.items():
            if k not in ("L", "W") or r["reps"] != 3:
                continue
            s0 = m[c, "S", d]
            if r["passes"] != 3 or s0["passes"] != 3:
                continue
            pairs.append(
                dict(
                    case=c,
                    policy=k,
                    D=d,
                    maps=d * plan["specs"][c]["maps"] // 20,
                    lift_cpu=r["cpu"],
                    projected_cpu=s0["cpu"],
                    cpu_ratio=s0["cpu"] / r["cpu"],
                    lift_wall=r["wall"],
                    projected_wall=s0["wall"],
                    wall_ratio=s0["wall"] / r["wall"],
                    lift_cpu_per_map=r["map_cpu"],
                    projected_cpu_per_map=s0["map_cpu"],
                    lift_cpu_per_layer=r["layer_cpu"],
                    projected_cpu_per_layer=s0["layer_cpu"],
                )
            )
        table("pairs.csv", pairs, check)
    for f, data in (
        ("layers.csv", cmirows),
        ("events.csv.gz", records),
        ("summary.csv", s),
        ("timings.csv", timing),
        ("failures.csv", failures),
    ):
        table(f, data, check)


if __name__ == "__main__":
    run("check" in sys.argv, "partial" in sys.argv)
