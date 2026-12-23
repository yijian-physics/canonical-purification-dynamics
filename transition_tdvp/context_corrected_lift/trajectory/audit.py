"""Independently grade every accepted prefix, including off-domain shared probes."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np

from . import campaign as sim

GUARD = 2.0e-6
LIMIT = 0.01


def near(a, b, tol=1.0e-9):
    assert abs(a - b) <= tol, (a, b)


def upper(rows):
    return max(s["error"] for s in rows) + GUARD


def status(value):
    if value < LIMIT:
        return "pass"
    return "loss" if value - 2 * GUARD >= LIMIT else "inconclusive"


def verify(r, n):
    assert 0 <= r["error"] <= 2.0001 and 0 <= r["norm_drift"] < 1.0e-8
    if "defect" in r:
        assert 0 <= r["defect"] < 1.0e-8 and 0 <= r["cut"] <= 1 and r["bond"] <= 32
        assert r["w"] <= 4 and r["work_rank"] >= 1
    if "loss4" not in r:
        return
    assert r["op"] == "mix"
    assert 0 <= r["motion"] < 2 and -1.0e-9 < r["overlap"] < 1.0 + 1.0e-9
    suffixes = ["4"] + (["6"] if n == 7 else [])
    if "queries" in r:
        suffixes.append("")
        q = r["queries"]
        assert r["off"] == min(b["off"] for b in q)
        assert r["r"] == max(b["off"] + b["r"] for b in q) - r["off"] < min(n, 7)
        j, d = r["j"], r["d"]
        for v in q:
            a, w, b, k = [v[x] for x in ("left", "w", "off", "r")]
            assert w <= 4 and 0 <= b <= a <= j < j + d <= a + w <= b + k <= n
            if "defect" in v:
                assert 0 <= v["defect"] < 1.0e-8
        assert 1 <= r["gate_rank"] <= 4 ** r["w"]
        assert any((v["left"], v["w"], v["r"]) == (r["left"], r["w"], r["picked"]) for v in q)
        assert r["best"] <= min(r["refit"], r["actual"], r["v2_error"]) + 1.0e-7
        near(r["v2_error"] ** 2, r["v2_inside"] ** 2 + r["missed"] ** 2)
        near(r["actual"] ** 2, r["inside"] ** 2 + r["outside_err"] ** 2)
        assert 0 <= r["outside"] <= 1.0 + 1.0e-8 and 0 <= r["missed"] <= r["motion"] + 1.0e-8
        assert abs(r["before_cut"] - r["error"]) <= r["displacement"] + 1.0e-9
    for s in suffixes:
        loss = r["loss" + s]
        near(loss, r["in" + s if s else "inc"] - r["out" + s])
        assert loss >= -1.0e-10
        assert r["best" + s] <= np.sqrt(max(loss, 0)) + 1.0e-7


def check_A(A, n, v, arm):
    assert A[-1]["status"] == "complete"
    assert A[0]["t"] == 0 and A[0]["error"] < 1.0e-10
    assert A[-1]["t"] == sim.clocks(v)[-1]
    assert A[-1]["elapsed"] <= 180.0
    assert all(a["elapsed"] <= b["elapsed"] for a, b in zip(A, A[1:]))
    for r in A:
        verify(r, n)
    if arm == "ranked":
        assert all(a["t"] < b["t"] for a, b in zip(A, A[1:]))
        assert set(sim.clocks(v)).issubset({r["t"] for r in A})
        near(A[-1]["elapsed"], A[-1]["seconds"])
        return
    seq = iter(A[1:])
    for t, h, _ in sim.lift.grid(sim.clocks(v), 0.05):
        for i, op in enumerate(sim.lift.strang(n, v, h)):
            r = next(seq)
            assert (r["t"], r["idx"], r["h"], r["op"], r["j"], r["d"], r["arg"]) == (
                t,
                i,
                h,
                op.kind,
                op.j,
                op.width,
                op.arg,
            )
        u = next(seq)
        assert (u["op"], u["idx"], u["t"], u["h"]) == ("A", -1, t, h)
        assert abs(u["error"] - r["error"]) <= u["split"] + 1.0e-8
    assert next(seq, None) is None


def check_B(branch, n, producer):
    B = branch["B"]
    p = branch["p"]
    assert B[-1]["layer_status"] == "complete" and B[-1]["op"] == "endpoint"
    assert branch["bt"] == B[-1]["elapsed"] <= 30.0
    for r in B:
        verify(r, n)
    done = [s for s in B if "loss4" in s]
    assert [r["j"] for r in done] == (list(range(0, n - 1, 2)) if p else [])
    for r in done:
        if producer == "ranked":
            near(r["arg"], p)
            near(r["u"], 9.0 if p == 0.5 else -0.5 * np.log1p(-2 * min(p, 1 - p)))
            group = [s for s in B[:-1] if s["idx"] == r["idx"]]
            assert [s["sub"] for s in group] == list(range(len(group)))
            assert group[-1]["final"] and group[0]["u"] == 0.0
        else:
            near(r["arg"], min(p, 1 - p))
    if producer != "ranked":
        assert [r["op"] for r in B[:-1]] == (
            (["w", "mix"] if p > 0.5 else ["mix"]) * (n // 2) if p else []
        )


def check_P(probe, n, arm, prep, warm):
    P = probe["P"]
    assert probe["status"] == "complete" and probe["time"] <= 12.0
    assert probe["conversion"] < 1.0e-8 and probe["history"] == warm
    assert probe["digest"] == prep["digest"]
    assert probe["off_domain"] == (arm == "ranked" and probe["skew"] > 1.0e-7)
    near(probe["input_error"], prep["B"][-1]["error"])
    for r in P:
        verify(r, n)
        assert r["j"] == n // 2 - 1 and r["d"] == 2
        near(r["arg"], -0.5 * np.expm1(-0.25))
        assert 0 <= r["incremental"] <= 2.0001
    if arm == "ranked":
        assert [s["sub"] for s in P] == list(range(len(P)))
        assert P[-1]["final"] and P[0]["u"] == 0.0
        near(P[-1]["u"], 0.125)
        near(P[0]["error"], probe["input_error"])
        near(P[0]["incremental"], probe["inc_gap"])
    else:
        assert len(P) == 1
    assert probe["time"] >= P[-1]["seconds"]


def assess(parts):
    maximum = max(upper(rows) for _, rows in parts)
    for phase, rows in parts:
        for idx, r in enumerate(rows):
            if status(upper([r])) == "pass":
                continue
            if r.get("split", 0) - GUARD >= LIMIT:
                flag = "split"
            elif r.get("best", 0) - GUARD >= LIMIT:
                flag = "support"
            elif r.get("actual", 0) - GUARD >= LIMIT:
                flag = "fit"
            elif "before_cut" in r and r["before_cut"] + GUARD < LIMIT:
                flag = "cut crossing"
            else:
                flag = "history or mixed"
            return dict(
                peak=maximum,
                status=status(maximum),
                first=phase,
                index=idx,
                first_t=r.get("t", ""),
                first_op=r["op"],
                flag=flag,
            )
    return dict(peak=maximum, status="pass", first="", index="", first_t="", first_op="", flag="")


def check_feedback(gates, enabled):
    previous = None
    for k, r in enumerate(gates):
        assert ("feedback" in r) == (enabled and r["op"] == "mix")
        if "feedback" not in r:
            continue
        f = r["feedback"]
        assert f["step"] == k and 0 <= f["seconds"] <= r["seconds"]
        assert f["bytes"] == 16 * 4 ** r["w"] and f["gap"] >= 0
        lo, hi = r["off"], r["off"] + r["r"]
        if previous is None:
            assert f["age"] == 0 and f["reason"] == "cold"
        else:
            old = previous["feedback"]
            overlap = min(r["left"] + r["w"], previous["left"] + previous["w"]) - max(
                r["left"], previous["left"]
            )
            if overlap <= 0 or old["step"] + 1 != k or old["age"] >= 3:
                assert f["age"] == 0 and f["reason"] in ("disjoint", "age", "intervening gate")
            else:
                assert 1 <= f["age"] == old["age"] + 1 <= 3 and f["overlap"] == overlap
                lo, hi = min(lo, old["lo"]), max(hi, old["hi"])
                assert f["request"] <= 0.00200001
                if f["reason"] == "tiny":
                    assert f["request"] < 1.0e-9
                else:
                    assert 0 <= f["defect"] < 1.0e-8 and f["rank"] <= 4 ** r["w"]
                    assert f["accepted"] == (
                        f["residual"] < f["request"] and f["change"] <= 0.00201
                    )
                    if f["accepted"]:
                        assert f["effective_defect"] < 1.0e-8
        assert f["lo"] == lo and f["hi"] == hi
        assert f["accepted"] == (f["reason"] == "accepted")
        previous = r


def depth(n, gates):
    """Minimum ordered layer count on these supports, fusing products on one window."""
    height = [0] * n
    for r in gates:
        a, w = r["left"], r["w"]
        value = max(height[a : a + w]) + 1
        height[a : a + w] = [value] * w
    return max(height) if gates else ""


def grade(prep, entry, trial):
    t, p = prep["t"], prep["p"]
    spin = [r for r in trial["A"] if r["t"] <= t]
    bath = prep["B"]
    P = entry["P"]
    parts = [("A", spin), ("B", bath), ("P", P)]
    stages = [r for _, s in parts for r in s]
    numerical = [r for r in stages if "defect" in r]
    feedback = [r["feedback"] for r in numerical if "feedback" in r]
    endpoint = spin[-1]
    assert endpoint["op"] == "A" and endpoint["t"] == t
    near(endpoint["elapsed"], prep["at"])
    out = dict(
        t=t,
        p=p,
        schedule=(p == -np.expm1(-t)),
        **assess(parts),
        **{k + "_peak": upper(s) for k, s in parts},
        A_final=endpoint["error"],
        B_final=bath[-1]["error"],
        P_final=P[-1]["error"],
        incremental=P[-1]["incremental"],
        inc_peak=max(r["incremental"] for r in P) + GUARD,
        **{
            k: entry[k]
            for k in ("input_error", "digest", "inc_gap", "skew", "negative", "off_domain")
        },
        **{
            k: P[-1].get(k, "")
            for k in (
                "backend",
                "motion",
                "overlap",
                "loss4",
                "best4",
                "w",
                "r",
                "loss",
                "best",
                "actual",
                "before_cut",
                "missed",
                "outside",
                "inside",
            )
        },
        A=prep["at"],
        B=prep["bt"],
        probe=entry["time"],
        standalone=prep["at"] + prep["bt"] + entry["time"],
        stored=max(r.get("bond", 0) for r in stages),
        work=max(r.get("work_rank", 0) for r in stages),
        depth=depth(trial["n"], numerical),
        gates=len(numerical),
        corrections=sum(f["accepted"] for f in feedback),
        max_age=max((f["age"] for f in feedback), default=""),
        max_reach=max((f["hi"] - f["lo"] for f in feedback), default=""),
        feedback_s=sum(f["seconds"] for f in feedback),
    )
    if "split" in endpoint:
        out.update(
            split_peak=max(r.get("split", 0) for r in spin),
            split_path_peak=upper(r for r in spin if r["op"] != "A"),
            A_cont_peak=upper(r for r in spin if r["op"] == "A"),
        )
    else:
        out.update(split_peak="", split_path_peak="", A_cont_peak=out["A_peak"])
    if trial["producer"] != "ranked" and "queries" in P[-1]:
        out.update(
            max_loss4=max(r["loss4"] for r in stages if "loss4" in r),
            max_loss=max(r["loss"] for r in stages if "loss" in r),
        )
    else:
        out.update(max_loss4="", max_loss="")
    return out


def load(data, i, producer, method, identity=sim.identity):
    path = data / f"{i}-{producer}-{method}.json.gz"
    with gzip.open(path, "rt") as source:
        r = json.load(source)
    n, v = sim.CASES[i]
    arm = producer if method in ("own", sim.COLD) else method
    assert (r["n"], r["V"], r["producer"], r["method"], r["arm"]) == (n, v, producer, method, arm)
    assert 0 < r["rss"] < 2048 and r["wall"] >= r["seconds"] > 0.0
    ident = identity(producer not in sim.BASE or arm not in sim.BASE)
    assert all(r[k] == v for k, v in ident.items())
    assert [(b["t"], b["p"]) for b in r["branches"]] == [
        (t, p) for t in sim.clocks(v) for p in sim.baths(t, v)
    ]
    return r


def decision(summary):
    """Release checks for the 184 connected branches. Swaps have no credit."""

    def own(arm):
        return {
            (r["n"], r["V"], r["t"], r["p"]): r
            for r in summary
            if r["method"] == "own" and r["arm"] == arm
        }

    v2, combined = own("lift"), own("combined")
    assert v2.keys() == combined.keys() and len(combined) == 184
    fields = {}
    for arm in sim.ARMS:
        rows = own(arm)
        assert rows.keys() == combined.keys()
        statuses = Counter(r["status"] for r in rows.values())
        passed = statuses["pass"]
        fields[arm] = dict(
            passed=passed,
            nonpass=len(rows) - passed,
            loss=statuses["loss"],
            inconclusive=statuses["inconclusive"],
            stops=statuses["budget"],
            first=dict(Counter(r["first"] for r in rows.values() if r["first"])),
            low_probe=sum(r["loss4"] <= 1.0e-4 and r["status"] == "pass" for r in rows.values()),
        )
    losses = [k for k in v2 if v2[k]["status"] == "pass" and combined[k]["status"] != "pass"]
    gains = [k for k in v2 if v2[k]["status"] != "pass" and combined[k]["status"] == "pass"]
    assert len(gains) - len(losses) == fields["combined"]["passed"] - fields["lift"]["passed"]
    return dict(
        count=184,
        arms=fields,
        regressions=len(losses),
        gains=len(gains),
        lost=losses,
        passed=(
            len(losses) <= 0.05 * 184
            and len(gains) >= len(losses)
            and fields["combined"]["stops"] == 0
        ),
    )


def audit(data=sim.OUT, base=False, write=True, loader=load):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    summary = []
    totals = []
    for i, (n, v) in enumerate(sim.CASES):
        common = {}
        for producer in sim.BASE if base else sim.ARMS:
            own = loader(data, i, producer, "own")
            A = own["A"]
            check_A(A, n, v, producer)
            for b in own["branches"]:
                check_B(b, n, producer)
                for s in b["B"]:
                    if "loss4" not in s:
                        continue
                    key = (b["t"], b["p"], s["j"])
                    prev = common.setdefault(key, s)
                    for k in ("loss4", "in4", "out4", "best4"):
                        near(prev[k], s[k], 2.0e-7)
            for method in ("own", *sim.consumers(producer)):
                if base and method not in ("own", *sim.BASE):
                    continue
                job = own if method == "own" else loader(data, i, producer, method)
                arm = job["arm"]
                warm = method == "own" and producer not in sim.BASE
                steps = (
                    [*A, *(s for b in own["branches"] for s in b["B"])] if method == "own" else []
                )
                aa = A[-1]["elapsed"] if method == "own" else 0.0
                bb = sum(b["bt"] for b in own["branches"]) if method == "own" else 0.0
                pp = 0.0
                for prep, trial in zip(own["branches"], job["branches"]):
                    assert trial["status"] == "complete"
                    entry = trial["probe"]
                    check_P(entry, n, arm, prep, warm)
                    P = entry["P"]
                    prev = common.setdefault((trial["t"], trial["p"]), P[-1])
                    for k in ("loss4", "in4", "out4", "best4", "motion", "overlap"):
                        near(prev[k], P[-1][k], 2.0e-7)
                    steps.extend(P)
                    pp += entry["time"]
                    if method == "own":
                        history = [r for r in A if r["t"] <= prep["t"]]
                        history.extend(prep["B"])
                        history.extend(P)
                    else:
                        history = P
                    check_feedback(
                        [r for r in history if "defect" in r], arm in ("combined", "correction")
                    )
                    score = grade(prep, entry, own)
                    summary.append(
                        dict(
                            n=n,
                            V=v,
                            producer=producer,
                            arm=arm,
                            method=method,
                            rss=max(own["rss"], job["rss"]),
                            **score,
                        )
                    )
                near(aa + bb + pp, job["seconds"], 1.0e-7)
                obs = sum(s.get("observer_s", 0.0) for s in steps)
                assert obs + job["seconds"] <= job["wall"] + 1.0e-6
                totals.append(
                    dict(
                        n=n,
                        V=v,
                        producer=producer,
                        arm=arm,
                        method=method,
                        A=aa,
                        B=bb,
                        P=pp,
                        seconds=job["seconds"],
                        observer_s=obs,
                        wall=job["wall"],
                        rss=job["rss"],
                        rows=len(job["branches"]),
                    )
                )
    assert len(summary) == 184 * (4 if base else 12)
    assert len(totals) == 8 * (4 if base else 12)
    print("Connected", Counter((r["arm"], r["status"]) for r in summary if r["method"] == "own"))
    if write and not base:
        result = decision(summary)
        (data.parent / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
        sim.old.save(data.parent / "scores.csv.gz", summary)
        sim.old.save(data.parent / "totals.csv", totals)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=sim.OUT)
    p.add_argument("--base", action="store_true")
    args = p.parse_args()
    audit(args.data, args.base)
