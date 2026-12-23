"""Additional N=17 B layer budget after .01 was interrupted. Keep original attempts."""

import argparse
from pathlib import Path
from unittest.mock import patch
from . import prefix

OUT = prefix.HERE / "more_b_data"
SECONDS = 240.0


def audit():
    report = []
    for arm in ("baseline", "candidate"):
        sub = f"{arm}_17"
        steps = prefix.read(OUT / sub / "steps.csv.gz")
        original = prefix.read(prefix.OUT / sub / "steps.csv.gz")
        a = prefix.stress(arm, 17)
        calls = prefix.read(OUT / sub / "calls.csv")
        assert (OUT / sub / "source.txt").read_bytes() == (
            prefix.OUT / sub / "source.txt"
        ).read_bytes()
        assert [(float(r["t"]), r["digest"]) for r in steps if r["k"] == "-1"] == [
            (float(r["t"]), r["digest"]) for r in a
        ]
        data = {(r["t"], r["k"], r["idx"]): r for r in steps}
        assert len(data) == len(steps) == len(a) + sum(int(c["count"]) for c in calls)
        for row in original:
            assert data[row["t"], row["k"], row["idx"]]["digest"] == row["digest"]
        for row in steps:
            t = float(row["t"])
            assert float(row["guard"]) == prefix.GUARD and float(row["radius"]) == prefix.radius(
                17, t
            )
            assert (
                abs(float(row["upper"]) - float(row["error"]) - prefix.GUARD - float(row["radius"]))
                < 1e-14
            )
        for t in prefix.CLOCKS:
            chan = [r for r in calls if float(r["t"]) == t]
            rows = [r for r in steps if float(r["t"]) == t]
            prev = rows[0]
            for j, c in enumerate(chan):
                assert int(c["k"]) == j and float(c["budget"]) == SECONDS
                assert c["solver"].endswith("adaptive" if arm == "baseline" else "scaling")
                part = [r for r in rows if int(r["k"]) == j]
                assert [int(r["idx"]) for r in part] == list(range(int(c["count"])))
                assert prev["digest"] == part[0]["digest"]
                prev = part[-1]
                if c["status"] == "complete":
                    assert abs(float(prev["u"]) - prefix.exposure(t, 9.0)[0]) < 1e-12
                else:
                    assert c == chan[-1]
            peak = max(float(r["upper"]) for r in rows)
            complete = sum(c["status"] == "complete" for c in chan)
            report.append(
                dict(
                    arm=arm,
                    t=t,
                    channels=complete,
                    upper=peak,
                    passed=complete == 8 and peak < 0.01,
                    A_s=chan[-1]["elapsed_a"],
                    B_s=chan[-1]["charged_s"],
                )
            )
    prefix.save(OUT / "summary.csv", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["baseline", "candidate", "audit"])
    p.add_argument("--cache", type=Path, default=Path("/private/tmp"))
    args = p.parse_args()
    if args.arm == "audit":
        audit()
    else:
        with patch.multiple(prefix, OUT=OUT, SECONDS=SECONDS):
            prefix.run(args.arm, 17, args.cache)
