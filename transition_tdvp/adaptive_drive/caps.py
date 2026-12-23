"""Post-hoc controlled replay of the second kick, without changing any trajectory.

Use the identical MPO entering the kick for every trial, with the paired kernel
and identical tail budget. A finite ceiling can force larger discarded weight.
"""

import csv
import numpy as np
from ..noncommuting_drive.grade import principal
from ..noncommuting_drive.worker import paired
from ..multilayer_scaling.worker import load, digest
from ..multilayer_scaling.driven import matrix, ROOT_RADIUS
from ..multilayer_scaling.grade import assess
from .design import DATA, KICK, CASES, config, raw, graded, tag, parent, read
from .tables import table


def measure():
    for c in CASES:
        key = tag(c, "tail1500")
        log = read(raw(key))
        e = config(c)["events"][11]
        y = load(parent.snap(key, 11))
        assert e["op"] == "kick" and digest(y) == log["calls"][11]["input"]
        before = read(graded(key))["states"][11]["raw"]
        after = principal(c, 12)
        for cap in (32, 48, 64, 80, 96, 128, 4 ** (parent.N // 2)):
            z, s = paired(y, e["j"], parent.decode(e["U"]), KICK, cap)
            err = float(np.linalg.norm(matrix(z) - after))
            labels = assess(err, ROOT_RADIUS)
            j = e["j"]
            yield dict(
                case=c,
                event=12,
                pre=before,
                cap=cap,
                bond1=z[j].shape[-1],
                bond2=z[j + 1].shape[-1],
                discard=s["discard"],
                **labels,
                pre_hash=digest(y),
            )


def check():
    with (DATA / "caps.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 28
    for c in CASES:
        t = tag(c, "tail1500")
        reference = read(graded(t))["states"]
        rows = [x for x in data if x["case"] == c]
        assert [int(x["cap"]) for x in rows] == [32, 48, 64, 80, 96, 128, 1024]
        for x in rows:
            assert x["pre_hash"] == reference[11]["digest"]
            assert float(x["pre"]) == reference[11]["raw"]
            assert max(int(x["bond1"]), int(x["bond2"])) <= int(x["cap"])
            assert x["point"] == assess(float(x["raw"]), ROOT_RADIUS)["point"]
        assert float(rows[-1]["discard"]) <= KICK**2
        assert abs(float(rows[-1]["raw"]) - reference[12]["raw"]) < 1e-8


if __name__ == "__main__":
    import sys

    if "--check" not in sys.argv:
        table("caps", list(measure()))
    check()
