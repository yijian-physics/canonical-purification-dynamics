"""Build like-for-like performance, mesh-validation, timing and censoring tables."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import json
import statistics

BASE = Path(__file__).parent
DATA = BASE / "results"
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    path = DATA / name
    if not rows:
        raise ValueError(f"empty table {name}")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=dict.fromkeys(k for row in rows for k in row),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def grid_signature(times):
    sequence = [round(float(t), 12) for t in times]
    return sha256(json.dumps(sequence).encode()).hexdigest()[:16]


def digest(cfg, model):
    # Parameters introduced after the first journal writes. Resolve their
    # original defaults so serializations of the same run stay comparable.
    defaults = {
        "ring": dict(refined=False),
        "pump": dict(
            chart="native",
            full_source=False,
            positive_shift=False,
            relative=0.22,
            split=False,
        ),
        "S120": dict(
            chart="native",
            range_check="bound",
            relative=0.0,
            speed_guard=False,
            fallback_metric="",
            lean_balance=False,
        ),
    }
    cfg = dict(defaults[model], **cfg)
    ignore = {
        "h",
        "mesh",
        "arm",
        "policy",
        "rep",
        "repeat",
        "seconds",
        "budget",
        "group",
    }
    settings = {
        k: (int(v) if isinstance(v, float) and v.is_integer() else v)
        for k, v in cfg.items()
        if k not in ignore
    }
    return sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def ring():
    large = {}
    if (DATA / "ring_large.csv").exists():
        for z in read(DATA / "ring_large.csv"):
            large[z["case"], float(z["t"])] = (
                float(z["signed_lower"]),
                float(z["signed_upper"]),
            )
    for path in sorted((DATA / "ring").glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        c = q["case"]
        ss = q["scored"]
        st = [s for r in q["records"] for s in r.get("stages", [])]
        for point in ss:
            independent = large.get((path.name[:-8], point["t"]))
            if independent and c["n"] > 16:
                point["lower"] = max(point["lower"], independent[0])
                point["upper"] = min(point["upper"], independent[1])
        accepted = [r for r in q["records"] if r["accepted"]]
        top = max(ss, key=lambda s: s["upper"])
        yield dict(
            model="ring",
            arm="S-PCG" if c["arm"] == "A" else "S-II-P",
            n=c["n"],
            rate=c["alpha"],
            horizon=c["T"],
            reached=q["reached"],
            status=q["status"],
            scope="accepted steps",
            policy=c["group"],
            mode="strict" if c["strict"] else "fast",
            cap=c["cap"],
            work=c["work"],
            mesh=c["h"],
            repeat=c["repeat"],
            family=digest(c, "ring"),
            case=path.name[:-8],
            predictor="unassisted",
            accepted_grid=grid_signature([0.0] + [r["t"] for r in accepted]),
            rss_scope="process high water",
            peak_lo=max(s["lower"] for s in ss),
            peak_hi=top["upper"],
            peak_t=top["t"],
            end_lo=ss[-1]["lower"],
            end_hi=ss[-1]["upper"],
            cert=max((float(r.get("cert_upper", 0)) for r in accepted), default=0.0)
            if c["strict"]
            else None,
            seconds=q["elapsed"],
            scoring=q["scoring_seconds"],
            rss=q["rss_mib"],
            steps=len(accepted),
            rejected=sum(not r["accepted"] for r in q["records"]),
            bond=max([2] + [r["root_bond"] for r in accepted]),
            work_bond=max((s["stored_force_bond"] for s in st), default=0),
            intermediate=max((s["work_peak"] for s in st), default=0),
            matvecs=sum(s["matvecs"] for s in st),
        )


def coherent(model):
    folder = "spin" if model == "S120" else "pump"
    for path in sorted((DATA / folder).glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        if "summary" not in q:
            continue
        s = q["summary"]
        if model == "S120":
            c = q["config"]
            rows = q["rows"]
            key = s["case"]
            yield dict(
                model=model,
                arm=s["arm"],
                n=s["n"],
                rate=None,
                horizon=s["target"],
                reached=s["reached"],
                status=s["status"],
                scope=s["peak_scope"],
                policy=s["policy"],
                mode="strict" if c["strict"] else "fast",
                cap=s["cap"],
                work=s["work"],
                mesh=s["mesh"],
                repeat=s["rep"],
                family=digest(c, "S120"),
                case=key,
                predictor="vacuum secant" if c.get("assist") else "unassisted",
                accepted_grid=grid_signature(
                    r["t"] for r in rows if r["kind"] in ("vacuum", "opening", "tdvp")
                ),
                rss_scope="preobserver process high water",
                peak_lo=s["peak_lower"],
                peak_hi=s["peak_upper"],
                peak_t=s["peak_time"],
                end_lo=s["end_lower"],
                end_hi=s["end_upper"],
                cert=s["certificate_upper"] if c["strict"] else None,
                seconds=s["evolution_seconds"],
                scoring=s["scoring_seconds"],
                rss=s["rss_mib"],
                steps=s["steps"],
                rejected=s["rejected"],
                bond=s["bond"],
                work_bond=s["force_work_peak"],
                intermediate=s["precompression_bond"],
                matvecs=s["matvecs"],
            )
        else:
            c = q["settings"]
            yield dict(
                model=model,
                arm=s["arm"],
                n=s["n"],
                rate=None,
                horizon=s["target_time"],
                reached=s["reached"],
                status="complete" if s["completed"] else s["failure"],
                scope=s["peak_type"],
                policy=s["group"],
                mode="fast",
                cap=s["state_cap"],
                work=s["work_cap"],
                mesh=s["mesh"],
                repeat=s["repeat"],
                family=digest(c, "pump"),
                case=s["case"],
                predictor="Gaussian assisted" if c["assisted"] else "unassisted",
                accepted_grid=grid_signature(
                    r["t"] for r in q["journal"] if r.get("accepted", True)
                ),
                rss_scope="evolution high water"
                if s.get("evolution_rss_bytes") is not None
                else "process including observer",
                peak_lo=s["peak_lower"],
                peak_hi=s["peak_upper"],
                peak_t=s["peak_time"],
                end_lo=s["endpoint_lower"],
                end_hi=s["endpoint_upper"],
                cert=None,
                seconds=s["elapsed"],
                scoring=s["scoring_seconds"],
                rss=(s.get("evolution_rss_bytes") or s["peak_rss_bytes"]) / 1048576,
                steps=s["steps"],
                rejected=sum(not a.get("accepted", True) for a in q["journal"]),
                bond=s["actual_state_bond"],
                work_bond=s["actual_work_bond"],
                intermediate=s["precompression_bond"],
                matvecs=s["matvecs"],
            )


def strict_pump():
    for path in sorted((DATA / "pump").glob("*.strict.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        s = q["summary"]
        c = q["settings"]
        pts = q["accepted"]
        last = pts[-1]
        top = max(pts, key=lambda a: a["error"])
        cfg = dict(c, strict=s["target"], witness=s["policy"])
        yield dict(
            model="pump",
            arm=s["arm"],
            n=s["n"],
            rate=None,
            horizon=s["stop"],
            reached=s["reached"],
            status="complete" if s["completed"] else (s["reason"] or "censored"),
            scope="accepted steps",
            policy=s["policy"],
            mode="strict",
            cap=c["cap"],
            work=c["work"],
            mesh=s["mesh"],
            repeat=0,
            family=digest(cfg, "pump"),
            case=path.name,
            predictor="Gaussian assisted" if c["assisted"] else "unassisted",
            accepted_grid=grid_signature(p["t"] for p in pts),
            rss_scope="unavailable" if not s.get("rss_mib") else "process high water",
            peak_lo=top["error"],
            peak_hi=top["error"],
            peak_t=top["t"],
            end_lo=last["error"],
            end_hi=last["error"],
            cert=s["certificate_peak"],
            seconds=s["elapsed"],
            scoring=s.get("scoring_seconds"),
            rss=s.get("rss_mib"),
            steps=len(pts) - 2,
            rejected=s["rejected"],
            bond=None,
            work_bond=None,
            intermediate=None,
            matvecs=None,
        )


def paired(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = tuple(
            r[k]
            for k in (
                "model",
                "rate",
                "n",
                "horizon",
                "mode",
                "scope",
                "predictor",
                "mesh",
                "family",
            )
        )
        groups[key][r["arm"]].append(r)
    out = []
    for key, arms in groups.items():
        if not all(a in arms for a in ("S-PCG", "S-II-P")):
            continue
        d = dict(
            zip(
                (
                    "model",
                    "rate",
                    "n",
                    "horizon",
                    "mode",
                    "scope",
                    "predictor",
                    "mesh",
                    "family",
                ),
                key,
            )
        )
        for label, arm in (("A", "S-PCG"), ("G", "S-II-P")):
            r = min(arms[arm], key=lambda a: (a["repeat"], a["case"]))
            d.update(
                {
                    label + "_" + k: r[k]
                    for k in (
                        "case",
                        "policy",
                        "status",
                        "cap",
                        "work",
                        "peak_lo",
                        "peak_hi",
                        "end_hi",
                        "seconds",
                        "rss",
                        "rss_scope",
                        "reached",
                        "accepted_grid",
                    )
                }
            )
        d["identical_accepted_grid"] = d["A_accepted_grid"] == d["G_accepted_grid"]
        out.append(d)
    return out


def classification(row, eps, stat):
    if row["status"] != "complete" or abs(row["horizon"] - row["reached"]) > 1e-8:
        return "censored"
    if stat == "path" and row["cert"] is not None and row["cert"] <= eps:
        return "certified stored endpoints"
    if row[stat_key(stat, "hi")] <= eps:
        return "observed success"
    if row[stat_key(stat, "lo")] > eps:
        return "measured failure"
    return "unresolved interval"


def stat_key(stat, suffix):
    return ("peak" if stat == "path" else "end") + "_" + suffix


def main():
    rows = (
        list(ring())
        + list(coherent("pump"))
        + list(coherent("S120"))
        + list(strict_pump())
    )
    write("trajectories.csv", rows)
    write("paired_settings.csv", paired(rows))
    outcomes = []
    accuracy = []
    budgets = []
    meshes = []
    timing = []
    by = defaultdict(list)
    for r in rows:
        by[
            tuple(
                r[k]
                for k in (
                    "model",
                    "n",
                    "rate",
                    "horizon",
                    "mode",
                    "scope",
                    "arm",
                    "predictor",
                )
            )
        ].append(r)
    for key, group in by.items():
        names = ("model", "n", "rate", "horizon", "mode", "scope", "arm", "predictor")
        common = dict(zip(names, key))
        for stat in ("path", "endpoint"):
            for eps in TARGETS:
                ok = []
                sets = defaultdict(list)
                for r in group:
                    kind = classification(r, eps, stat)
                    outcomes.append(
                        dict(
                            **common,
                            case=r["case"],
                            epsilon=eps,
                            stat=stat,
                            classification=kind,
                            prefix_failure=(
                                kind == "censored"
                                and stat == "path"
                                and r["peak_lo"] > eps
                            ),
                        )
                    )
                    if kind in ("certified stored endpoints", "observed success"):
                        ok.append(r)
                        sets[r["family"]].append(r)
                fastest = min(ok, key=lambda z: z["seconds"]) if ok else None
                accuracy.append(
                    dict(
                        **common,
                        stat=stat,
                        epsilon=eps,
                        trials=len(group),
                        successes=len(ok),
                        case=fastest["case"] if fastest else None,
                        rss_scope=fastest["rss_scope"] if fastest else None,
                        seconds=fastest["seconds"] if fastest else None,
                        rss_mib=fastest["rss"] if fastest else None,
                        realized_bond=fastest["bond"] if fastest else None,
                        work_cap=fastest["work"] if fastest else None,
                        min_observed_bond=min(
                            (r["bond"] for r in ok if r["bond"] is not None),
                            default=None,
                        ),
                        min_observed_work_cap=min(
                            (r["work"] for r in ok), default=None
                        ),
                        min_observed_rss=min(
                            (r["rss"] for r in ok if r["rss"] is not None), default=None
                        ),
                    )
                )
                candidates = [
                    (fam, rr)
                    for fam, rr in sets.items()
                    if any(
                        a["mesh"] * 1.3 <= b["mesh"]
                        and a["accepted_grid"] != b["accepted_grid"]
                        for a in rr
                        for b in rr
                    )
                ]
                if candidates and all(
                    r["bond"] is not None for _, ss in candidates for r in ss
                ):
                    fam, rr = min(
                        candidates,
                        key=lambda v: (
                            max(r["bond"] for r in v[1]),
                            max(r["work"] for r in v[1]),
                        ),
                    )
                    meshes.append(
                        dict(
                            **common,
                            stat=stat,
                            epsilon=eps,
                            family=fam,
                            bond=max(r["bond"] for r in rr),
                            cap=rr[0]["cap"],
                            work=rr[0]["work"],
                            meshes=" ".join(map(str, sorted({r["mesh"] for r in rr}))),
                            distinct_accepted_grids=len(
                                {r["accepted_grid"] for r in rr}
                            ),
                            cases=" ".join(r["case"] for r in rr),
                        )
                    )
        if key[4] == "fast":
            for seconds in (1, 5, 15, 30, 60, 120, 300):
                for memory in (128, 512, 2048):
                    ok = [
                        r
                        for r in group
                        if r["status"] == "complete"
                        and r["seconds"] <= seconds
                        and r["rss"] <= memory
                    ]
                    best = min(ok, key=lambda z: z["peak_hi"]) if ok else None
                    budgets.append(
                        dict(
                            **common,
                            seconds_limit=seconds,
                            rss_limit_mib=memory,
                            attainments=len(ok),
                            rss_scope=best["rss_scope"] if best else None,
                            best_peak_lower=best["peak_lo"] if best else None,
                            best_peak_upper=best["peak_hi"] if best else None,
                            case=best["case"] if best else None,
                        )
                    )
    series = defaultdict(list)
    for r in rows:
        series[
            r["model"],
            r["arm"],
            r["policy"],
            r["n"],
            r["rate"],
            r["horizon"],
            r["mesh"],
            r["family"],
        ].append(r)
    for key, rr in series.items():
        if len({r["repeat"] for r in rr}) < 2 or any(
            r["status"] != "complete" for r in rr
        ):
            continue
        t = [r["seconds"] for r in rr]
        m = [r["rss"] for r in rr]
        timing.append(
            dict(
                model=key[0],
                arm=key[1],
                policy=key[2],
                n=key[3],
                rate=key[4],
                horizon=key[5],
                mesh=key[6],
                family=key[7],
                scope=rr[0]["scope"],
                predictor=rr[0]["predictor"],
                cap=rr[0]["cap"],
                work=rr[0]["work"],
                count=len(t),
                median_seconds=statistics.median(t),
                min_seconds=min(t),
                max_seconds=max(t),
                mad_seconds=statistics.median(abs(v - statistics.median(t)) for v in t),
                median_rss_mib=statistics.median(m),
                peak=max(r["peak_hi"] for r in rr),
            )
        )
    write("classifications.csv", outcomes)
    write("matched_accuracy.csv", accuracy)
    write("matched_budget.csv", budgets)
    if meshes:
        write("mesh_validation.csv", meshes)
    if timing:
        write("repeated_timing.csv", timing)
    print(
        len(rows),
        "trajectories,",
        len(meshes),
        "two-mesh target rows,",
        len(timing),
        "repeated settings",
    )


if __name__ == "__main__":
    main()
