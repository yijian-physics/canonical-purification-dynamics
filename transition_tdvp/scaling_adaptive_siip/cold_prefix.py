"""Post-hoc cold-tolerance control on every newly reached interacting B prefix."""

import argparse
import hashlib
from functools import partial
from pathlib import Path
from unittest.mock import patch
from . import prefix

OUT = prefix.HERE / "cold_data"


def run(n, cache):
    s = prefix.scaling
    no_relaxation = partial(s.expose, policy=s.Policy(inexact=0.0))
    with patch.object(prefix, "OUT", OUT), patch.object(s, "expose", no_relaxation):
        prefix.run("candidate", n, cache)
    (OUT / f"candidate_{n}" / "control.txt").write_text(
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + "\n"
    )


def audit():
    results = []
    for n in (17, 33, 65):
        sub = OUT / f"candidate_{n}"
        orig = prefix.OUT / sub.name
        assert (sub / "control.txt").read_text().strip() == hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        assert (orig / "source.txt").read_bytes() == (sub / "source.txt").read_bytes()
        rows = prefix.read(sub / "steps.csv.gz")
        calls = prefix.read(sub / "calls.csv")
        primary = prefix.read(orig / "steps.csv.gz")
        a = {float(r["t"]): r["digest"] for r in rows if r["k"] == "-1"}
        assert a == {float(r["t"]): r["digest"] for r in primary if r["k"] == "-1"}
        assert len(rows) == len(a) + sum(int(r["count"]) for r in calls)
        for r in rows:
            t = float(r["t"])
            assert float(r["radius"]) == prefix.radius(n, t) and float(r["guard"]) == prefix.GUARD
            assert (
                abs(float(r["upper"]) - float(r["error"]) - prefix.GUARD - prefix.radius(n, t))
                < 1e-14
            )
        for t in prefix.CLOCKS:
            if t not in a:
                continue
            cs = [r for r in calls if float(r["t"]) == t]
            ep = [r for r in rows if float(r["t"]) == t]
            last = a[t]
            for k, c in enumerate(cs):
                assert int(c["k"]) == k and float(c["budget"]) == prefix.SECONDS
                assert c["solver"] == prefix.scaling.__name__ and float(c["inexact_steps"]) == 0
                part = [r for r in ep if int(r["k"]) == k]
                assert [int(r["idx"]) for r in part] == list(range(int(c["count"])))
                assert part[0]["digest"] == last
                if c["status"] == "complete":
                    assert abs(float(part[-1]["u"]) - prefix.exposure(t, 9.0)[0]) < 1e-13
                else:
                    assert c == cs[-1]
                last = part[-1]["digest"]
            peak = max(float(r["upper"]) for r in ep)
            count = sum(c["status"] == "complete" for c in cs)
            results.append(
                dict(
                    n=n,
                    t=t,
                    done=count,
                    upper=peak,
                    passed=count == n // 2 and peak < 0.01,
                    bond=max(int(c["max_rank"]) for c in cs),
                    B_s=cs[-1]["charged_s"],
                )
            )
    prefix.save(OUT / "summary.csv", results)
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, choices=(17, 33, 65))
    p.add_argument("--cache", type=Path, default=Path("/private/tmp"))
    args = p.parse_args()
    if args.n:
        run(args.n, args.cache)
    else:
        audit()
