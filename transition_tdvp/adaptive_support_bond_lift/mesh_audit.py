"""Recompute path grades and the signed drift identity from every physical factor."""

import csv, gzip, json, io, sys
from math import sqrt
from . import mesh as driver
from .mesh import CASES, path, mesh, sha, HERE, m
from .solver import TIERS


def close(a, b, tol=1e-8):
    assert abs(a - b) < tol, (a, b)


def cuts(r):
    assert r["new_bond"] <= min(128, r["rank"])
    assert len(r["cuts"]) == r["width"] - 1
    assert r["new_bond"] == max([1] + [c["rank"] for c in r["cuts"]])
    dd = 0.0
    for i, c in enumerate(r["cuts"]):
        room = sqrt(max(0, r["allowance"] ** 2 - dd) / (len(r["cuts"]) - i))
        close(room, c["allowance"])
        assert all(x >= y for x, y in zip(c["tails"], c["tails"][1:]))
        proposed = next((k for k, t in zip(TIERS, c["tails"]) if t <= room), 128)
        assert c["cap"] == proposed
        assert c["rank"] == min(c["natural"], proposed) <= c["full"]
        if c["rank"] == proposed:
            close(c["discard"], c["tails"][TIERS.index(proposed)])
        dd += c["discard"] ** 2
    close(r["cut"], dd)
    close(r["displacement"] ** 2, dd + (1 - r["norm"]) ** 2)


def verify(i, arm):
    a = json.load(gzip.open(path(i, arm)))
    n, v, t, h = CASES[i]
    assert (a["params"], a["case"], a["arm"]) == (list(CASES[i]), i, arm)
    assert a["source"] == sha(driver.__file__) and a["freeze"] == sha(HERE / "frozen.sha256")
    assert a["rss"] < 2048 and 0 < a["seconds"] <= 180 and a["observer"] > 0
    seq = a["sequence"]
    steps = []
    for time, dt, _ in mesh(i):
        ops = m.lift.strang(n, v, dt)
        steps.extend((time, k, op, k + 1 == len(ops)) for k, op in enumerate(ops))
    assert len(seq) == len(steps) == a["bill"]["gates"]
    disp = cross = ss = 0.0
    age = reach = 0
    prev = None
    mixes = []
    for idx, (r, (time, k, op, last)) in enumerate(zip(seq, steps)):
        assert r["time"] == time and r["idx"] == k and last == ("continuous" in r)
        assert r["j"] == op.j and r["d"] == op.width and r["kind"] == op.kind
        close(r["arg"], op.arg)
        assert max(r["defect"], r["drift"], r["norm_drift"]) < 1e-8
        assert r["seconds"] > 0 and r["elapsed"] >= r["seconds"]
        if arm == "joint":
            cuts(r)
        else:
            assert r["new_bond"] <= 32
        disp += r["displacement"]
        cross += r["cross"]
        ss += r["inc"] ** 2
        close(r["uncut"] ** 2, ss + cross)
        close(r["displacement"], r["actual_cut"])
        assert abs(r["pre"] - r["post"]) <= r["actual_cut"] + 1e-9
        assert abs(r["post"] - r["uncut"]) <= r["gap"] + 1e-9 <= disp + 1e-8
        if last:
            assert abs(r["post"] - r["continuous"]) <= r["splitting"] + 1e-9
        if op.kind != "mix":
            assert r["inc"] < 1e-8 and r["width"] == op.width
            prev = None
            continue
        mixes.append(r)
        w = r["width"]
        j, l = op.j, r["left"]
        qs = r["queries"]
        o = min(q["off"] for q in qs)
        end = max(q["off"] + q["r"] for q in qs)
        assert 0 <= o == r["off"] and end - o == r["r"] <= min(8, n - 1)
        for q in qs:
            assert (
                o
                <= q["off"]
                <= q["left"]
                <= j
                < j + op.width
                <= q["left"] + q["w"]
                <= q["off"] + q["r"]
                <= end
                <= n
            )
            assert q["w"] in (4, 6) and q.get("defect", 0) < 1e-8
        assert {4, w} | {q["w"] for q in qs} == set(map(int, r["geo"]))
        for ci, co, L, d in r["geo"].values():
            close(ci - co, L)
            assert d >= 0 and d**2 <= L + 2e-7
        assert r["inc"] + 1e-8 >= r["geo"][str(w)][3]
        if arm == "joint":
            trials = r["trials"]
            assert 1 <= len(trials) <= 4 and sum(q["selected"] for q in trials) == 1
            assert all(
                q["estimated_bytes"] <= 1024**3 or q["reason"] == "workspace" for q in trials
            )
        f = r["feedback"]
        assert f["step"] == idx and f["age"] <= 3
        if prev and prev["age"] < 3 and min(prev["end"], l + w) > max(prev["left"], l):
            o = min(o, prev["lo"])
            end = max(end, prev["hi"])
            assert f["age"] == 1 + prev["age"]
        else:
            assert f["age"] == 0
        assert (o, end) == (f["lo"], f["hi"])
        prev = dict(f, left=l, end=l + w)
        age = max(age, f["age"])
        reach = max(reach, end - o)
    peak = max(max(r["post"], r.get("continuous", 0)) for r in seq) + 2e-6
    assert seq[-1]["time"] == t
    out = dict(
        i=i,
        n=n,
        V=v,
        T=t,
        h=h,
        arm=arm,
        factors=len(seq),
        mix=len(mixes),
        seconds=a["seconds"],
        observer=a["observer"],
        rss=a["rss"],
        peak=peak,
        passed=peak < 0.01,
        first=next(
            (
                k
                for k, r in enumerate(seq, 1)
                if max(r["post"], r.get("continuous", 0)) + 2e-6 >= 0.01
            ),
            None,
        ),
        split=seq[-1]["post"],
        continuous=seq[-1]["continuous"],
        splitting=seq[-1]["splitting"],
        uncut=seq[-1]["uncut"],
        gap=seq[-1]["gap"],
        sum_cut=disp,
        max_cut=max(r["displacement"] for r in seq),
        cross=cross,
        rss_inc=sqrt(ss),
        max_inc=max(r["inc"] for r in seq),
        max_age=age,
        reach=reach,
        w6=sum(r["width"] == 6 for r in mixes),
        r6=sum(r["chosen_r"] == 6 for r in mixes),
        retries=sum(len(r.get("trials", [0])) - 1 for r in mixes),
        new=max(r["new_bond"] for r in seq),
        stored=a["bill"]["max_bond"],
        temporary=a["bill"]["work_bond"],
    )
    for group in ("fixed", "chosen"):
        vals = [max(0.0, r["geo"]["4" if group == "fixed" else str(r["width"])][2]) for r in mixes]
        out.update(
            {
                group + "_max": max(vals),
                group + "_sum": sum(vals),
                group + "_sum_sqrt": sum(map(sqrt, vals)),
            }
        )
    return out


def audit(write=False):
    records = []
    for i in range(len(CASES)):
        cur, joint = [verify(i, arm) for arm in ("current", "joint")]
        for name in ("fixed_max", "fixed_sum", "fixed_sum_sqrt", "splitting"):
            close(cur[name], joint[name])
        if i == 0:
            assert cur["mix"] == joint["mix"] == 320
            close(cur["continuous"], joint["continuous"])
        records.extend([cur, joint])
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    file = HERE / "mesh.csv"
    if write:
        file.write_text(buf.getvalue())
    else:
        assert file.read_text() == buf.getvalue()
    return records


if __name__ == "__main__":
    for a in audit("--write" in sys.argv):
        print(
            a["i"],
            a["arm"],
            *(
                f"{a[f]:.5g}"
                for f in (
                    "fixed_max",
                    "fixed_sum",
                    "fixed_sum_sqrt",
                    "chosen_max",
                    "chosen_sum",
                    "chosen_sum_sqrt",
                    "sum_cut",
                    "gap",
                    "uncut",
                    "splitting",
                    "continuous",
                    "peak",
                    "new",
                    "w6",
                )
            ),
        )
