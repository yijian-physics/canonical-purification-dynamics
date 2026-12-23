"""Instrument the common crossing driver with completed force traces."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

import argparse
import subprocess
from unittest.mock import patch
import cross


def run(arm, case, out, cache, extended=False):
    folder = cross.folder(out, case)
    old_collect = cross.crossing.collect
    old_cases = cross.cases
    traces = []

    def collect(tag, stats, states, runtime, t, k, det, rows, logs):
        for j, row in enumerate(stats.get("details", ())):
            traces.append(
                {
                    **row,
                    "ranks": " ".join(map(str, row["ranks"])),
                    "call": len(logs),
                    "k": k,
                    "clock": t,
                    "force": j,
                }
            )
        return old_collect(tag, stats, states, runtime, t, k, det, rows, logs)

    def cases():
        for key, p in old_cases():
            if extended and key == "primary_9_0.5":
                p["seconds"] *= 2
            yield key, p

    with patch.object(cross.crossing, "collect", collect), patch.object(cross, "cases", cases):
        cross.run(arm, case, out, cache)
    if traces:
        cross.crossing.save(folder / "forces.csv.gz", traces)
    (folder / "collector.sha256").write_text(cross.digest(Path(__file__)) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("baseline", "candidate"))
    p.add_argument("cases", nargs="*")
    p.add_argument("--out", type=Path)
    p.add_argument("--cache", type=Path, default=Path("/private/tmp"))
    p.add_argument("--extended", action="store_true")
    opts = p.parse_args()
    out = opts.out or cross.ROOT / ("cross_base" if opts.arm == "baseline" else "cross_candidate")
    if opts.extended:
        assert opts.cases == ["primary_9_0.5"]
        out = out / "extended"
    chosen = opts.cases or list(dict(cross.cases()))
    if len(chosen) > 1:
        for key in chosen:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(Path(__file__).resolve()),
                    opts.arm,
                    key,
                    "--out",
                    str(out),
                    "--cache",
                    str(opts.cache),
                ],
                check=True,
            )
    else:
        run(opts.arm, chosen[0], out, opts.cache, opts.extended)


if __name__ == "__main__":
    main()
