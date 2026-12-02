"""Matched S120 long-time conservation check from the original numerical vacuum."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from .spin_native_runs import run
from .branch_audit import read_roots
from .observer_connected import local_fidelity_lower

BASE = Path(__file__).parent / "results"


def main(replay=False):
    table = []
    for n, cap in ((16, 4), (32, 3)):
        for balanced in (False, True):
            spec = (n, cap, 1.5, 32.0, 0.005, 0.0001, 2**-10, 2, 2, 24, 1)
            if balanced:
                spec += (1,)
            tag = "tn_" + "_".join(str(v).replace(".", "p") for v in spec)
            if replay:
                run(spec)
            path = BASE / "spin" / "connected" / (tag + ".json.gz")
            with gzip.open(path, "rt") as stream:
                raw = json.load(stream)
            scores = {a["t"]: a for a in raw["scores"]}
            for t, root in read_roots(path.with_suffix("").with_suffix(".npz")):
                lower, pos = local_fidelity_lower(root, t) if t > 0 else (0.0, None)
                r = scores[t]
                stages = [v for v in raw["rows"] if v["kind"] == "tdvp" and v["t"] <= t]
                corrections = [v["balance"] for v in stages if "balance" in v]
                low = max(r["signed_lower"], lower)
                assert low <= r["signed_upper"] + 1e-10
                table.append(
                    dict(
                        n=n,
                        cap=cap,
                        balanced=balanced,
                        t=t,
                        steps=r["steps"],
                        lower=low,
                        upper=r["signed_upper"],
                        window_position=pos,
                        accepted_diagonal_corrections=sum(
                            c["accepted"] for c in corrections
                        ),
                        cumulative_correction=sum(
                            c["displacement"] for c in corrections
                        ),
                        source=path.name,
                    )
                )
    with (BASE / "conserved_diagonal.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    main(parser.parse_args().replay)
