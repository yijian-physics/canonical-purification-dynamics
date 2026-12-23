"""Independent inventory, geometry, locality, budget and signed-score reconstruction."""

from collections import Counter
from . import baseline as b, validate as v
from .baseline import HERE, old, obs, ref
from ...adaptive_support_bond_lift.scramble import audit as prev
from ...adaptive_support_bond_lift.scramble.audit import arm, close, contact, verify_geom


def key(s):
    return tuple(s[k] for k in prev.KEYS)


def archived():
    return {key(x): x for name in ("run", "pad") for x in old.read(ref.HERE / f"{name}.jsonl.gz")}


def matched(s, z):
    assert z["w"] == z["r"] == 6 and z["left"] == s["j"] - 2
    assert z["observer_s"] > 0 and 0 < z["rss"] < 2048
    assert z["input_error"] < 1.0e-10 and z["defect"] < 1e-9
    assert 0 <= z["projection"] <= z["oracle"] + 2e-8
    verify_geom(z["geometry"])
    close(z["oracle"], z["geometry"]["optimum"], 2e-7)
    for a in ("adaptive", "joint"):
        item = z[a]
        assert item["training"] >= 0 and item["target_error"] >= z["projection"] - 1e-10
        assert 0 <= item["outside"] and item["excess"] >= -2e-7 and item["defect"] < 1e-8
        assert item["rank"] >= 1 and item["split"] <= 128
        close(item["true_pre"], item["numerical_pre"], 2e-7)
        close(item["true_pre"] - item["excess"], z["geometry"]["optimum"])
        close(item["true_pre"] ** 2, item["outside_action"] ** 2 + item["inside_action"] ** 2)
        close(item["retained_norm"] ** 2 + item["discarded"], 1.0)
        close(item["cut_displacement"] ** 2, (item["retained_norm"] - 1) ** 2 + item["discarded"])
        assert abs(item["true_pre"] - item["post"]) <= item["cut_displacement"] + 2e-7
        assert len(item["queries"]) == 1 and item["queries"][0]["w"] == item["queries"][0]["r"] == 6
        assert not contact(s, item["queries"]) or s["mode"] != "preserve"
        r = arm(s, a)
        if (r.get("w"), r.get("r")) == (6, 6):
            close(item["true_pre"], r["true_pre"], 2e-7)
            close(item["training"], r["residual"], 2e-7)


def match(s, r):
    prev.score(s, r)
    if r["arm"] == "ranked":
        assert r["backend"] in ("orbit", "midpoint") or r["status"] != "complete"
        return
    if "entry" in r:
        # The same support, cap, cold feedback and query rules govern all four lift arms.
        prev.match(s, dict(r, arm="joint"))
        assert r["bill"]["estimated_peak"] <= 1024**3
        assert r["entry"]["feedback"]["step"] == 0
        assert r["bill"]["feedback_attempts"] == 0 and r["bill"]["feedback_accept"] == 0
        for q in r["entry"]["queries"]:
            if q.get("response"):
                diag = q["response"]
                assert q["elements"] > 0 and diag["condition"] >= 1
                assert min(diag[k] for k in ("near_null", "null_rhs", "regularization")) >= 0
    else:
        assert r["status"] not in ("complete", "budget") and r["decision"] == r["status"]
        assert r["failed"] and r["final_digest"] == s["setup_digest"] and len(r["steps"]) == 1


def controls(s):
    if len(s["arms"]) < 5:
        return
    for x, y in (("predict", "joint"), ("drift", "adaptive")):
        p, q = arm(s, x), arm(s, y)
        if p["status"] != q["status"] or p["status"] != "complete":
            continue
        assert (p["w"], p["r"], p["query_lo"], p["query_r"]) == (
            q["w"],
            q["r"],
            q["query_lo"],
            q["query_r"],
        )
        for k in ("true_pre", "numerical_pre", "residual"):
            close(p[k], q[k], 2e-7)
        close(p["steps"][-1][1], q["steps"][-1][1], 2e-7)


def check_ancestor(s, a):
    assert s["ops"] == a["ops"]
    if s["group"] == "primary":
        assert s["setup_digest"] == a["setup_digest"]
    for label in ("adaptive",):
        p, q = arm(s, label), arm(a, "joint")
        if p["status"] == q["status"] == "complete":
            close(p["true_pre"], q["true_pre"], 2e-7)
            close(p["numerical_pre"], q["numerical_pre"], 2e-7)
            for k in ("ci", "co", "loss", "optimum"):
                close(p["actual"][k], q["actual"][k], 2e-7)
    s["archived_input"] = s["setup_digest"] == a["setup_digest"]
    s["archived_target"] = s["target_digest"] == a["target_digest"]


def records(folder=HERE, full=True):
    original = archived()
    assert len(original) == 448
    old_inputs = prev.old_inputs()
    states = {}
    for fresh in (False, True) if full else (False,):
        phase = "held" if fresh else "replay"
        jobs = list(b.inventory(fresh))
        ids = b.source()
        records = iter(old.read(folder / f"baseline-{phase}.jsonl.gz"))
        if full:
            identity = v.source()
            extra = iter(old.read(folder / f"validate-{phase}.jsonl.gz"))
        for g, name, mode, seed in jobs:
            seq = []
            for d in (0, 1) if g == "swap" else (0, 16) if g in ("pad", "padfresh") else obs.DEPTHS:
                s = next(records)
                tag = g, name, mode, seed, d
                assert key(s) == tag and s["source"] == ids and tag not in states
                assert [r["arm"] for r in s["arms"]] == list(b.PRIMARY[:: (-1 if seed % 2 else 1)])
                assert (
                    s["W"] == (6 if name.startswith(("bridge", "swap")) else 4)
                    and s["R"] == s["W"] + 2
                )
                assert s["j"] == (
                    {"far9": 3, "interacting": 3, "matched": 3}.get(
                        name, 5 if g == "swap" else 7 if name.startswith("bridge") else 2
                    )
                )
                assert s["n"] == (
                    {"matched": 9, "interacting": 9, "extended": 11, "far7": 11, "far9": 12}.get(
                        name, 12 if g == "swap" else 16 if name.startswith("bridge") else 7
                    )
                )
                if g == "primary":
                    assert s["setup_digest"] == old_inputs[tag[1:]]
                if not fresh:
                    check_ancestor(s, original[tag])
                for r in s["arms"]:
                    match(s, r)
                if full:
                    t = next(extra)
                    assert key(t) == tag and t["source"] == identity
                    for k in ("ops", "n", "j", "setup_digest", "margin", "conversion"):
                        assert t[k] == s[k]
                    assert t["fresh_conversion"] < 1e-10 and t["gauge_change"] < 1e-10
                    if t["check"] is not None:
                        assert name in ("interacting", "matched", "far9")
                        for val in t["check"].values():
                            assert 0 <= val["error"] + val["tail"] < 1e-10
                    else:
                        assert t["target_digest"] == s["target_digest"]
                    s.update(
                        matched=t["matched"],
                        reexport=t["first_hash"],
                        reexport_delta=t["gauge_change"],
                        goal_agrees=t["target_digest"] == s["target_digest"],
                        conversion_detail=t["check"],
                    )
                    assert [r["arm"] for r in t["arms"]] == list(v.arms(*tag))
                    for r in t["arms"]:
                        match(
                            t
                            | {
                                "support4": s["support4"],
                                "bond": s["bond"],
                                "ci": s["ci"],
                                "co": s["co"],
                                "loss": s["loss"],
                                "optimum": s["optimum"],
                            },
                            r,
                        )
                    s["arms"].extend(t["arms"])
                    controls(s)
                    assert (t["matched"] is not None) == v.compare(*tag)
                    if t["matched"]:
                        matched(s, t["matched"])
                states[tag] = s
                seq.append(s)
            prev.cluster([dict(r, group="pad") for r in seq] if g == "padfresh" else seq)
        assert next(records, None) is None
        if full:
            assert next(extra, None) is None
    count = Counter(s["group"] for s in states.values())
    expected = dict(primary=240, repeat=36, swap=4, new=162, pad=6)
    if full:
        expected.update(fresh=162, padfresh=6)
    assert count == expected
    # The farther control is outside all candidate fitting intervals for the
    # same starting preparation. It is never substituted into the main count.
    for g, n, m, s, d in states:
        if n in ("far7", "far9"):
            if g in ("pad", "padfresh"):
                name = "matched"
            else:
                name = "extended" if n == "far7" else "interacting"
            group = {"pad": "new", "padfresh": "fresh"}.get(g, g)
            base = states[group, name, "preserve", s, 0]
            row = states[g, n, m, s, d]
            for k in ("ci", "co", "loss", "motion", "optimum"):
                close(base[k], row[k], 2e-7)
    return states


def release(states):
    primary = [s for s in states.values() if s["group"] == "primary"]
    names = ("adaptive", "joint", "ranked")
    outcomes = [[arm(s, k)["decision"] == "pass" for k in names] for s in primary]
    costs = {a: sum(arm(s, a)["cost"] for s in primary) for a in names}
    adaptive, joint, ranked = map(sum, zip(*outcomes))
    gains = sum(not x and y for x, y, _ in outcomes)
    regressions = sum(x and not y for x, y, _ in outcomes)
    assert gains - regressions == joint - adaptive
    return dict(
        n=len(primary),
        adaptive=adaptive,
        joint=joint,
        ranked=ranked,
        seconds=costs,
        gains=gains,
        regressions=regressions,
        gate=len(primary) == 240
        and regressions <= 12
        and joint >= adaptive - 12
        and costs["joint"] <= 3 * costs["adaptive"],
    )


def audit(path=HERE):
    from .lineage import verify

    assert __debug__
    cases = records(path)
    evidence = verify(path)
    print("Independent tensor re-exports", evidence)
    for row in cases.values():
        assert row["goal_agrees"] or row["conversion_detail"] is not None
        if "archived_input" in row and not (row["archived_input"] and row["archived_target"]):
            assert row["conversion_detail"] is not None
    decision = release(cases)
    print(
        "Test B",
        len(cases),
        "inputs",
        sum(len(s["arms"]) for s in cases.values()),
        "calls",
        decision,
    )
    return decision


if __name__ == "__main__":
    audit()
