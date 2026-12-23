"""Verify one-gate warm corrections and signed error decomposition on realized inputs."""

from math import sqrt
from ...predictor_drift_lift.trajectory.audit import near, legacy
from .schedules import old


def gate(r, n):
    if "defect" not in r:
        legacy.verify(r, n, "joint")
        return
    m = r["meta"]
    w, l, j, d = r["w"], r["left"], r["j"], r["d"]
    assert 0 <= l <= j < j + d <= l + w <= n and w <= min(6, n - 1)
    assert (m["left"], m["width"], m["rank"]) == (l, w, r["bond"])
    assert r["history"] == r["bill"]["gates"] and r["seconds"] > 0
    assert 0 <= r["error"] <= 2.0001 and 0 <= r["norm_drift"] < 1.0e-8
    assert (
        r["work_rank"] >= 1
        and 0 <= r["defect"] < 1.0e-8
        and r["bond"] <= max(r["split_rank"], r["exterior_rank"])
    )
    assert 0 <= r["cut"] <= 1 and 1 <= r["split_rank"] <= 128
    near(r["displacement"], r["cut_distance"], 1.0e-8)
    near(r["displacement"] ** 2, r["cut"] + (1.0 - sqrt(1.0 - r["cut"])) ** 2)
    assert abs(r["error"] - r["before_cut"]) <= r["cut_distance"] + 1.0e-8
    assert abs(r["incremental"] - r["pre_incremental"]) <= r["cut_distance"] + 1.0e-8
    assert abs(r["actual"] - r["before_cut"]) <= r["before"] + 1.0e-8
    cuts = m["cuts"]
    assert len(cuts) == w - 1 and max([1] + [c["rank"] for c in cuts]) == r["split_rank"]
    near(sum(c["discard"] ** 2 for c in cuts), r["cut"])
    if m["allowance"] == 0.0:
        for c in cuts:
            assert c["cap"] == 128 and c["rank"] == min(128, c["natural"])
            assert 1 <= c["natural"] <= c["full"]
            assert 0 <= c["discard"] <= 1.0e-9 + 1.0e-12
            assert (
                len(c["tails"]) == 5
                and min(c["tails"]) >= 0
                and c["tails"] == sorted(c["tails"], reverse=True)
            )
    else:
        assert not m.get("sweep", False)
        legacy.check_cuts(m, "joint")
    if "attempt" in m:
        a, k = m["attempt"]
        assert 0 <= a <= l <= j < j + d <= l + w <= a + k <= n
        assert k <= min(6, n - 1) and 0 < m["scratch"] <= 1024**3
    if m.get("composed"):
        assert m["attempt"] == [l, w]
        assert r["op"] != "mix" and "feedback" in m
        assert m["feedback"]["accepted"] and m["feedback"]["internal"]
        near(
            m["defect"], m["steering"] + m["physical_defect"] + m["steering"] * m["physical_defect"]
        )
        near(m["request"], m["feedback"]["prior"], 1.0e-8)
        assert 0 <= m["remaining"] <= m["request"] + 1.0e-9
    elif r["op"] != "mix":
        assert (j, d) == (l, w) and r["actual"] < 1.0e-9
    if r["op"] != "mix":
        return
    assert w in (4, 6) and l == old.core.geometry(n, j, d, w, w)[0]
    for width in (4, 6) if n > 6 else (4,):
        loss = r[f"loss{width}"]
        near(loss, r[f"in{width}"] - r[f"out{width}"])
        assert r[f"best{width}"] ** 2 <= loss + 2.0e-7
    for k, src in [("best", "best"), ("loss", "loss"), ("inc", "in"), ("out", "out")]:
        near(r[k], r[src + str(w)])
    assert r["actual"] + 1.0e-7 >= r["best"]
    assert -1.0e-9 <= r["overlap"] <= 1.0 + 1.0e-9
    assert r["feedback"] == m["feedback"]
    trials = m["trials"]
    assert 1 <= len(trials) <= 4 and sum(t["selected"] for t in trials) == 1
    assert sum(t["seconds"] for t in trials) <= r["seconds"] + 1.0e-8
    chosen = next(t for t in trials if t["selected"])
    assert (chosen["w"], chosen["r"]) == (w, r["picked"])
    assert r["queries"] == m["queries"] and 0 < r["r"] <= min(8, n - 1)
    lo, hi = r["off"], r["off"] + r["r"]
    assert min(q["off"] for q in r["queries"]) == lo
    assert max(q["off"] + q["r"] for q in r["queries"]) == hi
    assert 0 <= lo <= l and l + w <= hi <= n
    for q in r["queries"] + trials:
        info = q.get("response", {})
        if "projected" in info:
            assert m["moments"] and m["sweep"]
            vals = info["projected"]
            assert 1 <= len(vals) <= 9 and min(vals) >= 0 and vals[info["picked"]] == min(vals)
        assert (
            0 <= q["off"] <= q["left"] <= j < j + d <= q["left"] + q["w"] <= q["off"] + q["r"] <= n
        )
        if q.get("reason") == "workspace":
            assert q["estimated_bytes"] > 1024**3 and not q["selected"]
            continue
        assert lo <= q["off"] and q["off"] + q["r"] <= hi
        assert q["w"] in (4, 6) and 0 <= q.get("defect", 0.0) < 1.0e-8


def history(gates, n):
    for i, r in enumerate(gates):
        assert r["history"] == i + 1
        m = r["meta"]
        assert 0 <= m.get("moment_bytes", 0) <= 2048
        if m.get("sweep"):
            assert 0 < m["scratch"] <= 1024**3 and m["allowance"] == 0.0
        for side, cut, age in m.get("moments", []):
            assert side in (0, 1) and 1 <= age <= min(16, i)
            assert cut == r["left"] + side * r["w"]
            assert [side, cut] in gates[i - age]["meta"].get("emitted", [])
        if "feedback" not in m:
            continue
        f = r["meta"]["feedback"]
        assert f["step"] == i and 0 <= f["age"] <= 8 and 0 <= f["seconds"] <= r["seconds"] + 1.0e-9
        assert 0 <= f["lo"] < f["hi"] <= n
        if m.get("sweep") and f["accepted"]:
            assert 0 < f["prior"] <= 0.0050001 and i > 0
            prev = gates[i - 1]["meta"]["feedback"]
            assert f["age"] == prev["age"] + 1
            assert f["source_cut"] == prev["boundary"]
            near(f["prior"], prev["saved"], 1.0e-7)
        rank = f["filter_rank"]
        assert 0 <= rank <= min(32, 2 ** r["w"]) and f["bytes"] == 16 * rank**2
        assert (
            0 <= f["saved"] <= 0.0050001
            and f["remainder"] >= 0
            and f.get("request", 0) <= 0.0050001
        )
        if rank:
            assert rank > 1 and f["boundary"] in (r["left"], r["left"] + r["w"])
            assert 0 < f["boundary"] < n
        else:
            assert f["boundary"] is None and f["saved"] == 0


def branch(b, n):
    rows = b["B"]
    assert rows[-1]["layer_status"] == "complete" and rows[-1]["op"] == "endpoint"
    assert rows[-1]["elapsed"] == b["bt"] <= 30.0
    p = b["p"]
    assert [r["op"] for r in rows[:-1]] == (
        (["w", "mix"] if p > 0.5 else ["mix"]) * (n // 2) if p else []
    )
    assert [r["j"] for r in rows if "loss4" in r] == (list(range(0, n - 1, 2)) if p else [])
    for r in rows:
        gate(r, n)
        if "loss4" in r:
            near(r["arg"], min(p, 1.0 - p))
    probe = b["probe"]
    assert probe["history"] and probe["digest"] == b["digest"] and not probe["off_domain"]
    assert probe["conversion"] < 1.0e-8
    near(probe["input_error"], rows[-1]["error"])
    (r,) = probe["P"]
    assert (r["j"], r["d"]) == (n // 2 - 1, 2)
    assert r["seconds"] <= probe["time"] <= 12.0
    near(r["arg"], old.sim.Q)
    gate(r, n)


def decomposition(rows):
    """Telescoping contributions to the squared signed error against the split root."""
    total = rows[0]["error"] ** 2
    parts = {k: dict(count=0, action_sq=0.0, cross=0.0, cut=0.0) for k in ("mix", "coherent")}
    for r in rows:
        if "defect" not in r:
            continue
        near(total, r["before"] ** 2, 1.0e-9)
        a, b, c = r["actual"] ** 2, r["before_cut"] ** 2, r["error"] ** 2
        part = parts["mix" if r["op"] == "mix" else "coherent"]
        part["count"] += 1
        part["action_sq"] += a
        cross = b - r["before"] ** 2 - a
        assert abs(cross) <= 2 * r["before"] * r["actual"] + 1.0e-9
        part["cross"] += cross
        part["cut"] += c - b
        total = c
    near(
        total,
        rows[0]["error"] ** 2
        + sum(p[k] for p in parts.values() for k in ("action_sq", "cross", "cut")),
        1.0e-8,
    )
    return dict(
        split_final_error=sqrt(total),
        **{stage + "_" + k: v for stage, p in parts.items() for k, v in p.items()},
    )
