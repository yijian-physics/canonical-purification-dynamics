"""Independent Test B inventory, locality, geometry, data lineage and score checks."""

from collections import Counter
import numpy as np

from . import baseline as b, extra, frames as geom, run
from .baseline import HERE, old, obs
from . import outer, conversion
from ...context_corrected_lift.scramble.audit import (
    old_inputs,
    verify_geom,
    close,
    check_fit,
    max_schmidt_delta,
)

TIERS = (32, 48, 64, 80, 128)
KEYS = ("group", "case", "mode", "seed", "d")


def cluster(sequence):
    a = sequence[0]
    group, name, mode, seed, _ = (a[k] for k in KEYS)
    expected = list(geom.sequence(name, mode, seed))
    depths = (0, 16) if group == "pad" else (0, 1) if group == "swap" else obs.DEPTHS
    assert tuple(s["d"] for s in sequence) == depths
    for s in sequence:
        assert s["ops"] == [j for layer in expected[: s["d"] + 1] for j, _ in layer]
        l, j = s["j"] + 1 - s["W"] // 2, s["j"]
        blocked = {l - 1, j - 1, j, j + 1, l + s["W"] - 1}
        assert blocked.isdisjoint(s["ops"])
        assert all(0 <= i < s["n"] - 1 for i in s["ops"])
        verify_geom(s)
        verify_geom(s["support4"])
        delta = max(abs(s[k] - a[k]) for k in ("ci", "co", "loss", "optimum"))
        close(delta, s["geometry_drift"])
        close(abs(s["motion"] - a["motion"]), s["motion_drift"])
        assert delta < 2e-7 and s["motion_drift"] < 2e-7 and s["spectra_error"] < 1e-10
        for kind in ("input", "goal", "update"):
            vals = s["schmidt"][kind]
            assert len(vals) == s["n"] - 1
            for cut in vals:
                assert min(cut) >= 0 and max(np.diff(cut), default=0) <= 1.0e-12
                close(np.linalg.norm(cut), s["motion"] if kind == "update" else 1)
    if name in ("interacting", "matched"):
        assert a["motion"] > 0.01 and max_schmidt_delta(a, sequence[-1]) > 0.001


def score(s, r):
    pad = (4e-6 if s["W"] == 6 else 2e-6) + 2e-8 + s["conversion"]
    assert 0 <= s["conversion"] < 1.0e-10
    close(s["margin"], pad, 1.0e-15)
    times, errs = zip(*r["steps"])
    assert times[0] == 0 and 0 <= errs[0] < 1.0e-10 and min(errs) >= 0
    assert all(0 <= x < y <= 0.125 for x, y in zip(times, times[1:]))
    upper = max(errs) + pad
    close(upper, r["upper"], 1.0e-13)
    assert 0 < r["rss_mib"] < 2048 and min(r["cost"], r["observer"], s["prep"]) > 0
    close(r["total"], r["cost"] + s["prep"])
    if r["status"] != "complete":
        verdict = r["status"]
    elif times[-1] != 0.125 or r["cost"] > 4.0:
        verdict = "budget"
    elif upper < 0.01:
        verdict = "pass"
    elif max(errs) - pad >= 0.01:
        verdict = "loss"
    else:
        verdict = "inconclusive"
    assert verdict == r["decision"], (s["case"], r["arm"], verdict, r["decision"])


def trials(r):
    return r["entry"]["trials"] if "entry" in r else r["failed"][-1]["trials"]


def contact(s, items):
    circ = {k for i in s["ops"] for k in (i, i + 1)}
    return any(not circ.isdisjoint(range(q["off"], q["off"] + q["r"])) for q in items)


def match(s, r, timing=False):
    if r["arm"] == "ranked":
        return
    n, j = s["n"], s["j"]
    limit = min(8, n - 1)
    if r["arm"] != "46":
        options = trials(r)
        assert 1 <= len(options) <= 4
        selected = [q for q in options if q["selected"]]
        assert len(set((q["w"], q["r"]) for q in options)) == len(options)
        if not timing:
            assert set(r["windows"]) == {str(q["w"]) for q in options}
            for width, values in r["windows"].items():
                verify_geom(values)
                if int(width) == 4:
                    assert values == s["support4"]
                if int(width) == s["W"]:
                    for k, v in values.items():
                        close(v, s[k])
        for q in options:
            l, w, off, k = (q[x] for x in ("left", "w", "off", "r"))
            assert 0 <= off <= l <= j < j + 2 <= l + w <= off + k <= n and k <= limit
            assert l == j + 1 - w // 2 and w in (4, 6) and q["seconds"] >= 0
            assert (q["reason"] == "workspace") == (q["estimated_bytes"] > 1024**3)
            if q["reason"] != "workspace":
                assert q["defect"] < 1.0e-8
        if "entry" not in r:
            assert not selected and all(q["reason"] == "workspace" for q in options)
            assert r["status"] == "MemoryError" and r["final_digest"] == s["setup_digest"]
            return
        (chosen,) = selected
        assert all(chosen[k] == r[k] for k in ("left", "w", "r", "residual"))
        close(r["bill"]["rejected_s"], sum(q["seconds"] for q in options if not q["selected"]))
        assert sum(q["seconds"] for q in options) <= r["cost"]
        assert r["bill"]["proposals"] == len(options)
        assert r["bill"]["refused"] == sum(q["reason"] == "workspace" for q in options)
    meta = r["entry"]
    queries = meta["queries"]
    union = set()
    for q in queries:
        l, w, off, k = (q[x] for x in ("left", "w", "off", "r"))
        assert w in (4, 6) and 0 <= off <= l <= j < j + 2 <= l + w <= off + k <= n
        assert k <= limit and l == j + 1 - w // 2
        union.update(range(off, off + k))
    off, k = r["query_lo"], r["query_r"]
    assert union == set(range(off, off + k)) and k <= limit
    assert r["left"] == j + 1 - r["w"] // 2 and r["w"] <= r["r"] <= k
    fb = meta["feedback"]
    assert not fb["accepted"] and fb["reason"] == "cold" and fb["age"] == 0
    assert (fb["lo"], fb["hi"]) == (off, off + k)
    assert r["bill"]["max_unitary_defect"] < 1.0e-8 and meta["defect"] < 1.0e-8
    assert r["bill"]["depth"] == 1 and r["bill"]["fits"] == len(queries)
    if r["arm"] == "46":
        assert (r["w"], r["r"], len(queries)) == (4, 6, 4)
        if not timing:
            check_fit(s, r)
    else:
        full = {(q["left"], q["w"], q["off"], q["r"]) for q in queries}
        for t in options:
            if t["reason"] != "workspace":
                assert (t["left"], t["w"], t["off"], t["r"]) in full
        cap = 128 if r["arm"] in ("joint", "rank", "wide") else 32
        cuts = meta["cuts"]
        assert len(cuts) == r["w"] - 1
        assert max(a["rank"] for a in cuts) == r["split_rank"]
        assert max(a["full"] for a in cuts) == r["bill"]["work_bond"]
        close(sum(a["discard"] ** 2 for a in cuts), meta["cut"])
        close(meta["norm"] ** 2 + meta["cut"], 1.0)
        close(meta["displacement"], np.hypot(np.sqrt(meta["cut"]), 1 - meta["norm"]))
        assert meta["rank"] == r["retained"] <= max(s["bond"], cap)
        for c in cuts:
            assert 0 < c["rank"] == min(c["natural"], c["cap"]) <= c["full"]
            assert c["cap"] in TIERS and c["cap"] <= cap
            assert len(c["tails"]) == 5 and max(np.diff(c["tails"])) <= 1.0e-10
            if c["rank"] == c["cap"]:
                close(c["discard"], c["tails"][TIERS.index(c["cap"])])
        if not timing:
            assert r["actual"] == r["windows"][str(r["w"])]
            assert r["true_pre"] + 2.0e-7 >= r["actual"]["optimum"]
            close(r["numerical_pre"], r["true_pre"], 2.0e-7)
            assert abs(r["steps"][-1][1] - r["numerical_pre"]) <= meta["displacement"] + 2.0e-7
    if timing:
        return
    if not contact(s, queries):
        assert r["fit_drift"] < 1.0e-10
    if s["mode"] == "preserve" and (s["case"].startswith(("far", "bridge")) or r["arm"] == "46"):
        assert not contact(s, queries)


def table(stage, path):
    source = {"baseline": b.source, "extra": extra.source, "run": run.source, "timing": run.source}[
        stage
    ]()
    if stage in ("baseline", "extra"):
        schedule = (
            (*job, None, None) for job in (b.inventory() if stage == "baseline" else geom.jobs())
        )
    else:
        schedule = run.schedule(stage)
    records = iter(old.read(path / f"{stage}.jsonl.gz"))
    for group, name, mode, seed, d, arm in schedule:
        depths = (d,) if arm else (0, 1) if group == "swap" else obs.DEPTHS
        seq = []
        for depth in depths:
            s = next(records)
            assert s["source"] == source
            key = tuple(s[k] for k in KEYS)
            assert key == (group, name, mode, seed, depth)
            n, j = {
                "extended": (11, 2),
                "far7": (11, 2),
                "far9": (12, 3),
                "matched": (9, 3),
                "interacting": (9, 3),
                "bridge": (16, 7),
                "swap": (12, 5),
            }.get(name.split("_")[0], (7, 2))
            assert (n, j) == (s["n"], s["j"])
            assert s["W"] == (6 if group == "swap" or n == 16 else 4) and s["R"] == s["W"] + 2
            if arm:
                expected = (arm,)
            elif stage == "run":
                expected = run.arms(group, name, mode, seed, depth)
            else:
                expected = b.BASE[:: -1 if seed % 2 else 1]
            assert tuple(r["arm"] for r in s["arms"]) == expected
            for r in s["arms"]:
                score(s, r)
            yield key, s
            seq.append(s)
        if stage in ("baseline", "extra"):
            cluster(seq)
    assert next(records, None) is None


def records(path=HERE, stages=("baseline", "extra", "run", "timing")):
    original = old_inputs()
    states = {}
    timing = []
    paired = {}
    for stage in stages:
        for key, s in table(stage, path):
            if stage in ("baseline", "extra"):
                assert key not in states
                if s["group"] == "primary":
                    assert s["setup_digest"] == original[key[1:]]
                states[key] = s
            a = states[key]
            # Timings are an independent preparation. All four arms must see identical
            # tensors within the timing block, as must all arms within the first attempts.
            reference = paired.setdefault(key, s) if stage == "timing" else a
            assert all(
                s[k] == reference[k]
                for k in ("margin", "setup_digest", "target_digest", "ops", "conversion")
            )
            assert a["target_digest"] == s["target_digest"] and a["ops"] == s["ops"]
            if a["setup_digest"] != s["setup_digest"]:
                assert stage == "timing" and s["case"] == "matched"
                assert a["conversion"] + s["conversion"] < 1.0e-12
            for r in s["arms"]:
                match(a, r, stage == "timing")
            if stage == "timing":
                (r,) = s["arms"]
                if r["arm"] == "wide" and s["seed"] != geom.SEEDS[0]:
                    # Only the first seed has a fixed-width control in the main panel.
                    assert not any(x["arm"] == "wide" for x in a["arms"])
                else:
                    twin = arm(a, r["arm"])
                    if r["status"] == twin["status"] == "complete":
                        if a["setup_digest"] == s["setup_digest"]:
                            assert all(
                                r[k] == twin[k] for k in ("final_digest", "steps", "backend")
                            )
                        else:
                            assert r["backend"] == twin["backend"] and len(r["steps"]) == len(
                                twin["steps"]
                            )
                            for (u, x), (v, y) in zip(r["steps"], twin["steps"]):
                                assert u == v
                                close(x, y, 1.0e-11)
                timing.append(s)
            elif stage == "run":
                a["arms"].extend(s["arms"])
    assert Counter(s["group"] for s in states.values()) == dict(
        primary=240, repeat=36, swap=4, new=162
    )
    if "run" in stages:
        assert sum(len(s["arms"]) for s in states.values()) == 2 * 442 + 442 + 7 * 42
    if "timing" in stages:
        assert len(timing) == 72
    return states, timing


def arm(s, label):
    (r,) = (r for r in s["arms"] if r["arm"] == label)
    return r


def release(states):
    primary = [s for s in states.values() if s["group"] == "primary"]
    modes = ("46", "joint", "ranked")
    outcomes = [[arm(s, k)["decision"] == "pass" for k in modes] for s in primary]
    current, joint, ranked = map(sum, zip(*outcomes))
    gains = sum(not a and b for a, b, c in outcomes)
    regressions = sum(a and not b for a, b, c in outcomes)
    assert gains - regressions == joint - current
    return dict(
        n=len(primary),
        current=current,
        joint=joint,
        ranked=ranked,
        gains=gains,
        regressions=regressions,
        gate=bool(len(primary) == 240 and joint >= current and regressions <= 12),
    )


def outer_panel(path=HERE):
    """Check the separate farther-out V=3.25 controls, excluding them from the release tally."""
    expected = outer.source()
    seq = iter(old.read(path / "pad.jsonl.gz"))
    states = {}
    for seed in geom.SEEDS:
        members = []
        for d in (0, 16):
            s = next(seq)
            key = ("pad", "far9", "preserve", seed, d)
            assert tuple(s[k] for k in KEYS) == key and s["source"] == expected
            assert (s["n"], s["j"], s["W"], s["R"]) == (12, 3, 4, 6)
            assert tuple(r["arm"] for r in s["arms"]) == outer.ARMS
            for r in s["arms"]:
                score(s, r)
                match(s, r)
            states[key] = s
            members.append(s)
        cluster(members)
    assert next(seq, None) is None
    return states


def audit(path=HERE):
    assert __debug__
    states, timing = records(path)
    summary = release(states)
    panel = outer_panel(path)
    conversion.audit(path)
    for key, s in panel.items():
        base = states[("new", "matched", "preserve", s["seed"], 0)]
        for k in ("motion", "ci", "co", "loss", "optimum"):
            close(base[k], s[k], 2.0e-7)
    print(
        "Test B",
        len(states),
        "inputs,",
        len(panel),
        "supplementary,",
        len(timing),
        "fresh repeats",
        summary,
    )
    return summary


if __name__ == "__main__":
    audit()
