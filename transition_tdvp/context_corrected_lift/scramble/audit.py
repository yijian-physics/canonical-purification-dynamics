"""Independent coverage, locality and signed-score checks. Reads the immutable spools."""

from collections import Counter
import csv
import gzip
import itertools
from hashlib import sha256
import numpy as np
from .observer import DEPTHS, sequence_for
from .run import HERE, read, source_keys, schedule
from ...cmi_loss_complexity.scramble import physics as old


def close(a, b, tol=1e-10):
    assert abs(a - b) < tol, (a, b, tol)


def verify_geom(row):
    l = row["loss"]
    close(l, row["ci"] - row["co"])
    assert l >= -1.0e-10
    assert 0 <= row["optimum"] <= np.sqrt(max(0.0, l)) + 2.0e-7


def verdict(state, row):
    pad = state["conversion"] + 2e-8 + (4e-6 if state["n"] in (12, 16) else 2e-6)
    close(pad, state["margin"], 1.0e-15)
    assert state["conversion"] < 1.0e-10
    times, errs = zip(*row["steps"])
    assert times[0] == 0 and 0 <= errs[0] < 1.0e-10 and min(errs) >= 0
    assert all(0 <= a < b <= 0.125 for a, b in zip(times, times[1:]))
    guarded = max(errs) + pad
    close(guarded, row["upper"], 1.0e-13)
    assert (
        0 < row["rss_mib"] < 2048 and row["cost"] > 0 and row["observer"] > 0 and state["prep"] > 0
    )
    close(row["total"], row["cost"] + state["prep"])
    complete = times[-1] == 0.125 and row["status"] == "complete" and row["cost"] <= 4.0
    if not complete:
        decision = "budget"
    elif guarded < 0.01:
        decision = "pass"
    elif max(errs) - pad >= 0.01:
        decision = "loss"
    else:
        decision = "inconclusive"
    assert decision == row["decision"], (state["case"], row["arm"])
    return decision


def check_queries(b, r):
    wide = r["arm"] == "6/8"
    n, j = b["n"], b["j"]
    q = r["entry"]["queries"]
    union = set()
    for trial in q:
        left, width, off, radius = (trial[k] for k in ("left", "w", "off", "r"))
        assert width <= (6 if wide else 4)
        assert 0 <= off <= left <= j < j + 2 <= left + width <= off + radius <= n
        assert radius <= min(n - 1, 8 if wide else 6)
        union.update(range(off, off + radius))
    off, tot = r["query_lo"], r["query_r"]
    assert union == set(range(off, off + tot)) and tot <= min(n - 1, 8 if wide else 6)
    assert r["left"] == j + 1 - r["w"] // 2 and r["w"] <= r["r"] <= tot
    if r["arm"] == "combined":
        fb = r["entry"]["feedback"]
        assert not fb["accepted"] and fb["reason"] == "cold" and fb["age"] == 0
        assert (fb["lo"], fb["hi"]) == (off, off + tot)
        assert (r["w"], r["r"], len(q)) == (4, 6, 4)
    if r["arm"] == "single":
        assert (r["w"], r["r"], len(q)) == (4, 4, 1)
    if r["arm"] == "4/6":
        assert (r["w"], r["r"]) == (4, 6)
    if wide:
        assert (r["w"], r["r"]) == (6, min(8, n - 1))
    assert r["bill"]["max_unitary_defect"] < 1e-8 and r["entry"]["defect"] < 1e-8
    assert r["bill"]["depth"] == 1 and r["bill"]["fits"] == len(q)
    if r["arm"] == "v2" and r["r"] != tot:
        # A full-rank selected training span leaves zero missed displacement.
        assert r["entry"]["gate_rank"] == r["span"] == 4 ** r["w"]
    if b["mode"] == "preserve":
        assert all(union.isdisjoint({i, i + 1}) for i in b["ops"])
        assert r["fit_drift"] < 1e-10
    if b["d"] == 0:
        assert r["fit_drift"] < 1e-10
    assert r["retained"] <= max(32, b["bond"])


def check_fit(b, r):
    verify_geom(r["actual"])
    if r["w"] == b["W"]:
        close(r["actual"]["loss"], b["loss"])
    assert r["span"] <= 4 ** r["w"] and 0 <= r["outside"] <= 1 + 1.0e-10
    assert r["training"] >= 0 and r["residual"] >= 0
    assert min(r["true_pre"], r["original"]) + 2e-7 >= r["actual"]["optimum"]
    close(r["original"] ** 2, r["original_inside"] ** 2 + r["missing"] ** 2)
    close(r["true_pre"] ** 2, r["inside"] ** 2 + r["residual_outside"] ** 2)
    close(r["numerical_pre"], r["true_pre"], 2e-7)
    assert abs(r["steps"][-1][1] - r["numerical_pre"]) <= r["entry"]["displacement"] + 2e-7


def max_schmidt_delta(a, b):
    return max(
        np.linalg.norm(np.array(list(itertools.zip_longest(s, t, fillvalue=0))) @ [1.0, -1.0])
        for s, t in zip(a["schmidt"]["input"], b["schmidt"]["input"])
    )


def effective(b, key):
    return max(
        int(np.sum(np.cumsum(np.array(vals[::-1]) ** 2) > 1.0e-6)) for vals in b["schmidt"][key]
    )


def check_cluster(cluster):
    base = cluster[0]
    name, mode, seed = [base[k] for k in ("case", "mode", "seed")]
    expected = list(sequence_for(name, mode, seed))
    depths = (0, 1) if base["group"] == "swap" else DEPTHS
    assert tuple(b["d"] for b in cluster) == depths
    for b in cluster:
        assert b["ops"] == [i for layer in expected[: b["d"] + 1] for i, _ in layer]
        left = b["j"] + 1 - b["W"] // 2
        edges = [left, b["j"], b["j"] + 2, left + b["W"]]
        assert all(i not in (x - 1 for x in edges) and i != b["j"] for i in b["ops"])
        verify_geom(b)
        verify_geom(b["support4"])
        delta = max(abs(b[k] - base[k]) for k in ("ci", "co", "loss", "optimum"))
        close(delta, b["geometry_drift"])
        close(abs(b["motion"] - base["motion"]), b["motion_drift"])
        assert delta < 2e-7 and b["motion_drift"] < 2e-7 and b["spectra_error"] < 1e-10
        for kind in ("input", "goal", "update"):
            assert len(b["schmidt"][kind]) == b["n"] - 1
            for vals in b["schmidt"][kind]:
                assert min(vals) >= 0 and max(np.diff(vals), default=0) <= 1.0e-12
                close(np.linalg.norm(vals), b["motion"] if kind == "update" else 1.0)
    if name == "interacting":
        assert base["motion"] > 0.01 and max_schmidt_delta(base, cluster[-1]) > 0.001


def classify(b, r):
    result = r["decision"]
    if result == "loss":
        if r["arm"] == "ranked":
            return "ranked error"
        if r["actual"]["optimum"] - b["margin"] >= 0.01:
            return "support"
        if r["numerical_pre"] + b["margin"] < 0.01:
            return "compression"
        return "fit"
    if result == "budget" and r["status"] not in ("complete", "budget"):
        return "solver stop"
    return result


def table(path):
    for stage in ("baseline", "frozen", "timing"):
        pool = iter(read(path / f"{stage}.jsonl.gz"))
        identities = source_keys(stage)
        for group, name, mode, seed, depth, arm in schedule(stage):
            depths = (depth,) if arm else (0, 1) if group == "swap" else DEPTHS
            records = []
            for d in depths:
                b = next(pool)
                assert b["source"] == identities
                if "recovery" in b:
                    rec = b["recovery"]
                    assert stage == "frozen" and rec["driver"] == "gesvd on failure"
                    assert sha256((HERE / "recover.py").read_bytes()).hexdigest() == rec["digest"]
                    for ev in rec["events"]:
                        assert ev["gap"] < 1.0e-10 and ev["reason"] == "SVD did not converge"
                        assert 1 <= ev["cut"] < b["n"] and len(ev["matrix_digest"]) == 64
                assert [b[k] for k in ("group", "case", "mode", "seed", "d")] == [
                    group,
                    name,
                    mode,
                    seed,
                    d,
                ]
                n = {"extended": 11, "interacting": 9, "bridge": 16, "swap": 12}.get(
                    name.split("_")[0], 7
                )
                assert b["n"] == n and b["j"] == (2 if n == 11 else n // 2 - 1)
                assert b["W"] == (6 if n in (12, 16) else 4) and b["R"] == b["W"] + 2
                expected = []
                if stage == "baseline" or group != "primary":
                    expected.extend(["v2", "4/6"])
                    if mode != "preserve" or n not in (9, 11):
                        expected.append("6/8")
                    expected.append("ranked")
                if stage != "baseline":
                    expected.extend(["single", "combined"])
                if not seed % 2:
                    expected.reverse()
                if arm:
                    expected = [arm]
                assert [r["arm"] for r in b["arms"]] == expected
                for r in b["arms"]:
                    verdict(b, r)
                    if r["arm"] != "ranked" and not arm:
                        check_queries(b, r)
                        check_fit(b, r)
                records.append(b)
                yield stage, (name, mode, seed, d), b
            if not arm:
                check_cluster(records)
        assert next(pool, None) is None


def old_inputs():
    result = {}
    for group, name, mode, seed, *_ in schedule("baseline"):
        with gzip.open(old.HERE / "data" / f"{name}-{mode}-{seed}-rows.csv.gz", "rt") as f:
            for b in csv.DictReader(f):
                if b["arm"] == "v2":
                    result[name, mode, seed, int(b["d"])] = b["setup_digest"]
    assert len(result) == 240
    return result


def records(path=HERE):
    old_digest = old_inputs()
    results = {}
    repeats = []
    for stage, k, b in table(path):
        if stage == "baseline":
            assert old_digest[k] == b["setup_digest"]
        if k in results:
            a = results[k]
            assert all(a[q] == b[q] for q in ("setup_digest", "target_digest", "margin"))
            if stage == "timing":
                (r,) = b["arms"]
                twin = next(z for z in a["arms"] if z["arm"] == r["arm"])
                assert all(r[q] == twin[q] for q in ("final_digest", "steps", "backend"))
                repeats.append(b)
            else:
                assert stage == "frozen" and b["group"] == "primary"
                assert all(a[q] == b[q] for q in ("schmidt", "motion", "ci", "co", "optimum"))
                a["arms"].extend(b["arms"])
        else:
            assert stage != "timing"
            results[k] = b
    assert len(results) == 424 and len(repeats) == 54
    return results, repeats


def audit(path=HERE):
    assert __debug__
    results, repeats = records(path)
    stats = Counter(
        (b["group"], r["arm"], r["decision"]) for b in results.values() for r in b["arms"]
    )
    print("Test B", len(results), "inputs,", len(repeats), "fresh repeats", stats)
    return results, repeats


if __name__ == "__main__":
    audit()
