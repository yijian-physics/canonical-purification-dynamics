"""Grade every physical prefix and verify signed accumulation identities."""

import csv, json, gzip
import numpy as np
from . import drift as d, second
from .drift import HERE, sha
from pathlib import Path


def read(i, arm, rev):
    source = second if rev else d
    path = source.data(i, arm)
    with gzip.open(path, "rt") as f:
        run = json.load(f)
    assert run["case"] == i and run["arm"] == arm
    assert run["source"] == sha(Path(d.__file__)) and run["freeze"] == sha(HERE / "frozen.sha256")
    if rev:
        assert run["launcher"] == sha(Path(second.__file__)) and run["revision"] == sha(
            HERE / "revision.sha256"
        )
    assert tuple(run[k] for k in ("n", "v", "t", "dt")) == source.CASES[i]
    return run


def near(a, b, tol=1e-9):
    assert abs(a - b) < tol, (a, b)


def verify(run, rev):
    n, v, t, dt = (run[k] for k in ("n", "v", "t", "dt"))
    arm = run["arm"]
    b = run["bill"]
    assert run["rss"] < 2048 and run["observer_s"] > 0 and run["seconds"] > 0
    assert b["max_width"] <= 4 and b["max_fit"] <= min(n - 1, 6) and b["max_bond"] <= 32
    seq = run["sequence"]
    grid = list(d.m.lift.grid([t], dt))
    index = 0
    ss = cross = travel = peak = 0.0
    prev = None
    height = np.zeros(n)
    first = None
    spans = []
    logs = []
    for time, h, _ in grid:
        ops = d.m.lift.strang(n, v, h)
        for k, op in enumerate(ops):
            r = seq[index]
            assert (r["t"], r["kind"], r["idx"], r["j"], r["d"], r["arg"]) == (
                time,
                op.kind,
                k,
                op.j,
                op.width,
                op.arg,
            )
            assert ("continuous" in r) == (k == len(ops) - 1)
            if "continuous" in r:
                assert abs(r["continuous"] - r["post"]) <= r["splitting"] + 1.0e-9
                assert abs(r["continuous"] - r["uncut_continuous"]) <= r["gap"] + 1e-9
            l, w = r["l"], r["w"]
            height[l : l + w] = height[l : l + w].max() + 1
            assert r["defect"] < 1e-8 and r["rank"] <= 32 and r["replay_diff"] < 1e-9
            assert r["elapsed"] >= (seq[index - 1]["elapsed"] if index else 0)
            near(r["actual_cut"], r["displacement"])
            near(r["before"], seq[index - 1]["post"] if index else 0.0)
            assert abs(r["inc"] - r["numerical_pre"]) <= r["before"] + 1e-9
            assert abs(r["post"] - r["numerical_pre"]) <= r["displacement"] + 1e-9
            travel += r["displacement"]
            assert abs(r["post"] - r["uncut"]) <= r["gap"] + 1e-9 <= travel + 2e-9
            ss += r["inc"] ** 2
            cross += r["cross"]
            near(ss, r["rss_error"] ** 2, 1e-12)
            near(ss + cross, r["uncut"] ** 2, 1e-10)
            peak = max(peak, r["post"], r.get("continuous", 0))
            if first is None and peak + 2.0e-6 >= 0.01:
                first = index
            if op.kind == "mix":
                spans.append((l, w, r["off"], r["r"]))
                assert 0 <= l <= op.j and op.j + op.width <= l + w <= n and w <= 4
                near(r["ci"] - r["co"], r["loss"])
                assert r["best"] ** 2 <= r["loss"] + 2e-9 and r["best"] <= r["inc"] + 1e-7
                near(r["inside"] ** 2 + r["external"] ** 2, r["inc"] ** 2)
                if arm.startswith("v2"):
                    near(r["external"], r["missed"], 2e-8)
                a, bound = r["off"], r["off"] + r["r"]
                assert a == min(q["off"] for q in r["queries"])
                assert bound == max(q["off"] + q["r"] for q in r["queries"])
                assert 0 <= a <= l and l + w <= bound <= n and r["r"] <= min(n - 1, 6)
                f = r["feedback"]
                assert (f is None) == (arm.split("-")[0] in ("v2", "fit", "single"))
                if f is not None:
                    logs.append(f)
                    assert f["step"] == index and f["age"] <= (1 if arm == "short" else 3)
                    assert 0 <= f["seconds"] <= r["seconds"] and f["bytes"] <= 4096
                    if f["age"]:
                        assert prev["step"] == index - 1 and prev["age"] + 1 == f["age"]
                        a, bound = min(a, prev["lo"]), max(bound, prev["hi"])
                        assert f["request"] <= 0.0020001 and f["overlap"] > 0
                    assert (f["lo"], f["hi"]) == (a, bound)
                    assert f["accepted"] == (f["reason"] == "accepted")
                    if "residual" in f:
                        assert f["defect"] < 1e-8
                        assert f["accepted"] == (
                            f["residual"] < f["request"] and f["change"] <= 0.00201
                        )
                    prev = f
            else:
                assert r["inc"] < 1e-10
            index += 1
    assert len(seq) == index == b["gates"] and int(max(height)) == b["depth"]
    near(run["seconds"], seq[-1]["elapsed"])
    near(sum(f["seconds"] for f in logs), b.get("feedback_s", 0))
    assert sum(f["accepted"] for f in logs) == b.get("feedback_accept", 0)
    if arm.endswith("-nocut"):
        assert travel < 1e-8

    def mx(key):
        return max(r.get(key, 0.0) for r in seq)

    return dict(
        freeze=rev + 1,
        i=run["case"],
        n=n,
        v=v,
        t=t,
        dt=dt,
        arm=arm,
        factors=index,
        mix=len(spans),
        first=first,
        passed=peak + 2e-6 < 0.01 and run["seconds"] <= 180,
        peak=peak + 2e-6,
        continuous=mx("continuous"),
        splitting=mx("splitting"),
        split=mx("post"),
        uncut_peak=mx("uncut"),
        gap=mx("gap"),
        final=seq[-1]["post"],
        uncut=seq[-1]["uncut"],
        rss_error=ss**0.5,
        cross=cross,
        share=cross / (ss + cross),
        max_inc=mx("inc"),
        max_loss=mx("loss"),
        max_opt=mx("best"),
        feedback=b.get("feedback_accept", 0),
        seconds=run["seconds"],
        observer=run["observer_s"],
        feedback_s=b.get("feedback_s", 0),
        reach=max([0] + [f["hi"] - f["lo"] for f in logs]),
        age=max([0] + [f["age"] for f in logs]),
        rss=run["rss"],
        depth=b["depth"],
        rank=b["max_bond"],
        work=b["work_bond"],
        max_defect=mx("defect"),
    ), spans


def decision(table, rev, inds):
    def col(arm, key):
        return np.array([table[i, arm][key] for i in inds])

    def ratio(key, other="fit"):
        return col("combined", key) / col(other, key)

    ratios = ratio("peak")
    origin = table[0, "combined"]
    r = dict(
        improvements=int(sum(ratios < 1)),
        peak_ratio=float(np.median(ratios)),
        uncut_ratio=float(np.median(ratio("uncut"))),
        cost_ratio=float(np.median(ratio("seconds"))),
        timing=bool(max(col("combined", "seconds")) < 180),
        cross=float(np.median(col("combined", "cross"))),
        v2_cross=float(np.median(col("v2", "cross"))),
        anchor=origin["peak"],
        anchor_split=origin["final"],
        fit_anchor=table[0, "fit"]["final"],
        rss_up=int(sum(ratio("rss_error") > 1)),
        ratios=ratios.tolist(),
    )
    if rev:
        r.update(
            history_wins=int(sum(ratio("peak", "instant") < 1)),
            history_ratio=float(np.median(ratio("peak", "instant"))),
        )
    r["met"] = bool(
        r["improvements"] >= 4
        and r["peak_ratio"] <= 0.95
        and r["uncut_ratio"] < 1
        and r["cost_ratio"] < 4
        and r["cross"] < r["v2_cross"]
        and r["anchor"] < 0.01
        and r["anchor_split"] < r["fit_anchor"]
        and r["timing"]
    )
    return r


def audit(write=True):
    details, table, windows = [], {}, {}
    results = {}
    for rev, source in enumerate([d, second]):
        for i, arm in source.jobs():
            row, spans = verify(read(i, arm, rev), rev)
            table[i, arm] = row
            details.append(row)
            windows[i, arm] = spans
        for i in range(len(source.CASES)):
            assert windows[i, "combined"] == windows[i, "fit"]
        results[str(rev + 1)] = decision(table, rev, range(1 + 6 * rev, 7 + 6 * rev))
        if rev:
            results["refit_old"] = decision(table, rev, range(1, 7))
    assert not results["1"]["met"] and abs(results["1"]["peak_ratio"] - 0.95470455) < 1e-7
    if write:
        with (HERE / "spin.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(details[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(details)
        (HERE / "spin.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    print(audit())
