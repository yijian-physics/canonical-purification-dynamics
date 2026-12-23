"""Check all isolated endpoints and plans, and delegate independent sub-study audits."""

import argparse, csv, gzip, json, itertools
from collections import Counter
from .interior import (
    verify,
    OUT,
    HERE,
    read,
    label,
    cases,
    VSET,
    TIMES,
    PROBS,
    EARLY,
    np,
    GUARD,
    END,
    controls,
    solver,
)
from .refine import grid as refined
from .field import grid as field
from ..dynamical_markov.lift_run import save

ARCHIVE = HERE / "interior.jsonl.gz"


def records():
    with gzip.open(ARCHIVE, "rt") as f:
        return [json.loads(row) for row in f]


def pack():
    paths = sorted(OUT.glob("*.json.gz"))
    if not paths:
        raise ValueError("empty replay directory")
    rows = [read(f) for f in paths]
    validate(rows, replay=True)
    ARCHIVE.write_bytes(
        gzip.compress(b"".join(gzip.decompress(f.read_bytes()) + b"\n" for f in paths), mtime=0)
    )


def expected():
    for n in [5, 7, 9]:
        for row in cases(n, n == 9):
            if n < 9 or row in set(cases(9)) or row[-1] == "main":
                yield (n, *row)
    for row in refined():
        yield 7, *row
    yield from field()
    for n, t, p in itertools.product([11, 13, 17, 25], TIMES, [0.0, 0.5]):
        yield n, 0.0, t, p, "main"
    for v, t, p in itertools.product([0.5, 4.0], [0.2, 0.5], [0.0, 0.5]):
        yield 11, v, t, p, "extra"
    for line in (HERE / "stops.txt").read_text().splitlines():
        yield 9, *map(float, line.split()), "retry"


def group(v):
    if min(abs(v - 0.0001), abs(v - 0.1)) < 1e-9:
        return "boundary"
    return "low" if v < 0.0001 else "high" if v > 0.1 else "middle"


def grade(x, margin):
    if x["peak"] - margin >= 0.01:
        return "loss"
    if not x["complete"]:
        status = x.get("status", "budget")
        if "workspace" in status:
            return "memory"
        return "time" if status in ["budget", "complete"] else status
    return "pass" if x["peak"] + margin < 0.01 else "uncertain"


def key(r):
    return tuple(r[k] for k in ("n", "v", "t", "p", "kind"))


def inspect(r, identity):
    n, v, t, p, kind = key(r)
    j = n // 2 - 1
    assert r["identity"] == identity and len(r["digest"]) == 64 and r["j"] == j
    margin = GUARD + r.get("delta", 0.0)
    assert margin >= GUARD and r["input_error"] < (0.001 if kind == "extra" else 1e-10)
    assert abs(r["root"]["norm"] - 1) < 1e-9 and abs(r["output"]["norm"] - 1) < 1e-9
    assert 0 < r["rss"] < 2048 and r["prep"] > 0 and r["observer"] > 0
    assert -1e-8 <= r["overlap"] <= 1 + 1e-8
    for tag in ["root", "update", "output", "velocity"]:
        q = r[tag]
        assert len(q["ranks"]) == n - 1 and max(q["ranks"]) == q["rank"] >= 1
    windows = r["windows"]
    assert "4" in windows and ("6" in windows or n == 5)
    for w, q in windows.items():
        assert int(w) == q["w"] and q["left"] == solver.start(n, j, 2, int(w))
        assert abs(q["ci"] - q["co"] - q["L"]) < 1e-9 and min(q["ci"], q["co"], q["L"]) >= -1e-8
        bound = np.sqrt(-2 * np.expm1(-max(0.0, q["L"]) / 2))
        assert q["d"] <= bound + max(3e-7, 2 * margin) and bound <= np.sqrt(max(q["L"], 0)) + 1e-9
    s = r["ranked"]
    budget = 16 if kind == "retry" else 8 if n >= 9 else 4
    assert r["budget"] == budget
    assert s["trace"][0][0] == 0 and abs(s["trace"][0][1] - r["input_error"]) < 1e-9
    assert all(a[0] < b[0] <= END for a, b in zip(s["trace"], s["trace"][1:]))
    assert s["peak"] == max([r["input_error"]] + [q[1] for q in s["trace"]])
    assert s["complete"] == (
        s["status"] == "complete" and s["trace"][-1][0] == END and s["seconds"] <= budget
    )
    assert s["seconds"] > 0 and s["rss"] < 2048
    assert s["matvecs"] >= 0 and abs(s["per_call"] * max(1, s["matvecs"]) - s["action_s"]) < 1e-10
    assert not s["residuals"] or max(s["residuals"]) <= s["max_res"] + 1e-9
    if r["projected"]:
        proj = r["projected"]
        assert len(proj["ritz"]) <= 12 and proj["dim"] > 0 and proj["ratio"] >= 1
    assert set(r["gates"]) == set(dict(controls(n, t, p)))
    gates = []
    for arm, control in controls(n, t, p):
        m = r["gates"][arm]
        Q = m["queries"]
        w = m["width"]
        rmax = min(6, n - 1) if control is None else control[1]
        assert m["cap"] == (32 if control is None else control[2])
        assert 2 <= w <= m["r"] <= rmax < n
        assert m["left"] == windows[str(w)]["left"]
        assert m["off"] == min(q["off"] for q in Q)
        assert m["off"] + m["r"] == max(q["off"] + q["r"] for q in Q)
        for q in Q:
            assert (
                0 <= q["off"] <= q["left"] <= j
                and j + 2 <= q["left"] + q["w"] <= q["off"] + q["r"] <= n
            )
            assert q["w"] <= (4 if control is None else control[0])
            assert q["defect"] < 1e-8 and 1 <= q["rank"] <= 4 ** q["w"]
        if control is None:
            assert m["wide"] == (m["impurity"] > 0.03 and n > 6)
        else:
            assert len(Q) == 1 and (w, m["r"]) == control[:2]
        assert any((q["w"], q["r"]) == (w, m["chosen_r"]) for q in Q)
        assert m["bill"]["fits"] == len(Q) and m["bill"]["depth"] == 1
        assert abs(m["drift"] - r["input_error"] ** 2) < 1e-9 and m["peak"] == max(
            r["input_error"], m["post"]
        )
        assert m["complete"] == (m["seconds"] <= budget) and m["rss"] < 2048
        assert abs(m["pre"] - m["post"]) <= m["displacement"] + r["input_error"] + 1e-7
        g = windows[str(w)]
        assert g["d"] <= min(m["pre"], m["refit"]) + 1e-6
        gates.append(
            dict(
                arm=arm,
                **{
                    k: m[k]
                    for k in "width r chosen_r cap refit pre post gate_rank displacement seconds rss".split()
                },
                max_trial_width=max(q["w"] for q in Q),
                queries=len(Q),
                depth=m["bill"]["depth"],
                fit=m["bill"]["fit_s"],
                act=m["bill"]["action_s"],
                split=m["bill"]["compress_s"],
                loss=g["L"],
                opt=g["d"],
                score=m["peak"] + margin,
                status=grade(m, margin),
                total=r["prep"] + m["seconds"],
            )
        )
    a = gates[0]
    row = dict(
        n=n,
        v=v,
        t=t,
        p=p,
        kind=kind,
        **{k: r[k] for k in "digest bond input_error prep observer overlap".split()},
        margin=margin,
        ci=windows["4"]["ci"],
        co=windows["4"]["co"],
        loss=windows["4"]["L"],
        bin=group(windows["4"]["L"]),
        opt=windows["4"]["d"],
        loss6=windows.get("6", {}).get("L"),
        opt6=windows.get("6", {}).get("d"),
        motion=r["update"]["norm"],
        entropy=r["root"]["entropy"],
        **{k: r[k]["rank"] for k in ["root", "output", "update", "velocity"]},
        condition=r["velocity"].get("supported_ratio"),
        ritz=(r["projected"] or {}).get("ratio"),
        lift=a["score"],
        lift_status=a["status"],
        width=a["width"],
        fit_region=a["r"],
        refit=a["refit"],
        pre=a["pre"],
        lift_s=a["seconds"],
        lift_rss=a["rss"],
        selected_loss=a["loss"],
        selected_opt=a["opt"],
        ranked=s["peak"] + margin if s["complete"] else None,
        ranked_status=grade(s, margin),
        ranked_s=s["seconds"],
        ranked_total=r["prep"] + s["seconds"],
        ranked_rss=s["rss"],
        methods="+".join(s["methods"]),
        **{
            k: s[k]
            for k in "backend max_rank work_rank velocity_bond max_dim max_res retries rank_retries iterations matvecs per_call action_s source_s solve_s setup_s scratch_bytes tile_cache history_bytes real_cache".split()
        },
    )
    return row, gates


def inventory(data):
    records = []
    for n, v, t, p in itertools.product([5, 7, 9, 11, 13, 17, 25], VSET, TIMES + EARLY, PROBS):
        r = data.get((n, v, t, p, "early" if t in EARLY else "main")) or data.get(
            (n, v, t, p, "extra")
        )
        records.append(
            dict(
                n=n,
                v=v,
                t=t,
                p=p,
                grid="early" if t in EARLY else "main",
                observed=r["kind"] if r else "",
                v2=r["lift_status"] if r else "unrun",
                ranked=r["ranked_status"] if r else "unrun",
            )
        )
    save(HERE / "inventory.csv", records)


def validate(items, replay=False):
    identity = verify()
    data = {}
    gates = []
    for r in items:
        k = key(r)
        assert k not in data
        row, gs = inspect(r, identity)
        data[k] = row
        gates.extend(dict(zip(("n", "v", "t", "p", "kind"), k), **g) for g in gs)
    assert set(data) == set(expected()), (set(expected()) - set(data), set(data) - set(expected()))
    for (n, v, t, p, k), row in data.items():
        if k == "retry":
            orig = data[n, v, t, p, "main"]
            assert (replay or orig["ranked_status"] == "time") and row["digest"] == orig["digest"]
    for tail in csv.DictReader((HERE / "tails.csv").open()):
        k = (9, *[float(tail[q]) for q in ["v", "t", "p"]], "main")
        assert (float(tail["lower"]) > 0.01) == (data[k]["output"] > 80)
        data[k]["tail_bound"] = float(tail["lower"])
    rows = list(data.values())
    save(HERE / "probes.csv", rows)
    save(HERE / "gates.csv.gz", gates)
    inventory(data)
    print(len(rows), "interior probes including repeats,", len(gates), "gates")
    print(Counter((r["n"], r["ranked_status"]) for r in rows if r["kind"] == "main"))
    return rows


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--pack", action="store_true")
    p.add_argument("--interior", action="store_true")
    args = p.parse_args()
    if args.pack:
        pack()
    validate(records(), args.pack)
    if args.interior:
        return
    from .joins import audit as joins
    from .trajectory import audit as traj, refine as sensitivity
    from .scramble import audit as scrambling

    joins.audit()
    traj.audit()
    sensitivity.audit()
    from .trajectory import corners

    corners.audit()
    scrambling.audit()


if __name__ == "__main__":
    main()
