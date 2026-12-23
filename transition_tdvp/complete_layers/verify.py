"""Independent release gate on the stored trials. Run after the physical checks."""

import sys
from collections import Counter
from .common import DATA, HERE, cases, read, sha, parse, schedule
from .run import N, BASE, PLAN, jobs, ident, settings
from .tables import tab, headline, run


def hashes(write):
    manifest = HERE / "SHA256SUMS"
    lines = []
    for f in sorted(HERE.rglob("*")):
        if (
            f == manifest
            or not f.is_file()
            or any(
                (part.startswith(".") and part != ".gitattributes") or part == "__pycache__"
                for part in f.relative_to(HERE).parts
            )
        ):
            continue
        lines.append(sha(f) + "  " + f.relative_to(HERE).as_posix() + "\n")
    if write:
        manifest.write_text("".join(lines))
    assert manifest.read_text() == "".join(lines), "archive digest mismatch"
    print("Verified", len(lines), "file digests")


def verify():
    assert __debug__
    p = read(PLAN)
    assert p["reviewed"] == p["fetched"] == BASE
    assert (
        p["p"] == 0.25
        and p["depths"] == [1, 6, 10, 20]
        and p["threshold"] == 0.01
        and p["guard"] == 2e-6
    )
    assert set(p["threads"].values()) == {"1"}
    assert p["jobs"] == [t for n in N for t in jobs(n)]
    assert len(set(p["jobs"])) == 200 and set(p["specs"]) == {c for n in N for c in cases(n)}
    assert all(o == settings(int(a), k) for a, v in p["options"].items() for k, o in v.items())
    for n in N:
        prep = read(DATA / f"prep{n}.json")
        for c in cases(n):
            spec = p["specs"][c]
            model, _, j, h = parse(c)
            b = prep[c[-2:]]
            assert b["digest"] == spec["source"] and b["error"] < (1.1e-5 if n <= 12 else 5e-5)
            assert spec["J"] == j and spec["eta"] == h and spec["n"] == n
            q = 1 if model == "A" else 2
            ev = schedule(n, q)
            assert q == spec["sites"] and len(ev) == spec["maps"] == 20 * n // q
            for d in range(20):
                layer = ev[d * n // q : (d + 1) * n // q]
                assert all(l == d + 1 for l, _ in layer)
                assert sorted(x for _, sites in layer for x in sites) == list(range(n))
                assert [sites[0] for _, sites in layer] == list(range(d % q, n, q))
                if q == 2:
                    assert all(t[1] == (t[0] + 1) % n for _, t in layer)
                    if d % 2:
                        assert layer[-1][1] == (n - 1, 0)
    selected = [t for t in p["jobs"] if headline(t)]
    assert len(selected) == 72
    for prefix, expected in [(DATA, p["jobs"]), (DATA / "serial", selected)]:
        for folder in ("runs", "scores"):
            assert {f.name for f in (prefix / folder).glob("*.json.gz")} == {
                t + ".json.gz" for t in expected
            }
    starts = [read(DATA / "serial" / "runs" / (t + ".json.gz"))["start"] for t in selected]
    assert all(y > x for x, y in zip(starts, starts[1:]))
    # Compare serialized tensor coordinates including compact lift factors.
    if "check" in sys.argv or "manifest" in sys.argv:

        def snapshots(prefix, t):
            return [row["state"] for row in read(prefix / "runs" / (t + ".json.gz"))["calls"]]

        for t in selected:
            expected = snapshots(DATA, t[:-1] + "1")
            assert snapshots(DATA, t) == snapshots(DATA / "serial", t) == expected, t
        print("Matched all repeat snapshot digests in the two timing series.")
    run(check=True)
    rows = tab("summary.csv")
    assert len(rows) == 4 * len(p["jobs"])
    trials = Counter()
    for a in rows:
        c, k, r = ident(a["tag"])
        n = int(a["n"])
        depth = int(a["D"])
        expected = depth * n // p["specs"][c]["sites"]
        grades, outputs = map(int, (a["graded"], a["outputs"]))
        assert 0 <= grades <= outputs <= expected == int(a["requested"])
        assert a["status"] in ("pass", "miss", "stopped", "ungraded", "uncertain")
        if a["status"] == "pass":
            assert grades == outputs == expected and float(a["peak"]) < 0.01 and not a["first"]
        if a["status"] == "miss":
            assert int(a["miss"]) <= grades and float(a["peak"]) >= 0.01
        if n <= 12:
            assert grades == outputs
        if n > 10:
            continue
        assert (
            grades == outputs == expected
            and a["stop"] == "complete"
            and a["status"] in ("pass", "miss")
        )
        assert int(a["small"]) + int(a["large"]) + int(a["intermediate"]) == expected
        assert int(a["seam_calls"]) == (depth // 2 if c.startswith("B") else 0)
        assert float(a["cpu"]) > 0 and float(a["wall"]) > 0 and float(a["rss"]) > 0
        if k in "LS" and r == 1:
            trials[c, k, depth] += 1
    assert len(trials) == 128 and set(trials.values()) == {1}
    for a in tab("timings.csv"):
        assert float(a["spread"]) < 1e-7 and int(a["passes"]) in (0, int(a["reps"]))
    times = {(a["case"], a["policy"], a["D"]): a for a in tab("timings.csv")}
    for a in tab("pairs.csv"):
        for k in (a["policy"], "S"):
            r = times[a["case"], k, a["D"]]
            assert r["passes"] == r["reps"] == "3"
    print(
        "Validated 128 primary core comparisons by case, solver and depth, plus wider placements and repeats."
    )
    print("All depth rows", dict(Counter(r["status"] for r in rows)))


if __name__ == "__main__":
    verify()
    if "manifest" in sys.argv or "check" in sys.argv:
        hashes("manifest" in sys.argv)
