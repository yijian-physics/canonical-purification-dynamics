"""Reproduce and audit the diagnostic tables separately from solver timings."""

import csv
import subprocess
import sys
import numpy as np

from .circuit import Gate, apply, circuit, norm, optimum, schmidt, truncate
from .circuit_probe import DATA
from ..adaptive_bond_scaling.design import WORK

BASIC = {
    "9bhalf": [2, 3, 23],
    "9dhalf": [2, 3, 23],
    "11bhalf": [2, 3, 27],
    "11dhalf": [2, 3, 27],
    "9buniform": [221, 374],
    "9duniform": [162, 374],
    "13bhalf": [],
}
PEEL = {c: BASIC[c] for c in ("9dhalf", "11dhalf", "13bhalf")}


def collect(scratch, peeling):
    rows = []
    for case, events in (PEEL if peeling else BASIC).items():
        source = scratch / ((case[:-4] + "peel" if peeling else case) + ".csv")
        with source.open() as f:
            a = list(csv.DictReader(f))
        assert len(a) == (len(events) * (28 if case.startswith("9") else 32) if events else 8) * (
            1.5 if peeling else 1
        )
        rows.extend(a)
    dest = DATA / ("circuit_schmidt.csv" if peeling else "circuit.csv")
    with dest.open("w") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    check(dest, peeling)


def check(dest, peeling):
    with dest.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == (282 if peeling else 480)
    keys = set()
    scores = {}
    for r in rows:
        key = tuple(
            r[k] for k in ("case", "event", "incoming", "target", "width", "cap", "gate_size")
        )
        assert (key, r["depth"]) not in keys
        keys.add((key, r["depth"]))
        m = {k: float(v) for k, v in r.items() if k not in ("case", "incoming", "target")}
        assert all(np.isfinite(list(m.values())))
        assert m["unitarity"] < 2.0e-10 and m["drift"] < 2.0e-10
        assert m["chi"] <= m["cap"] and m["span"] == m["width"] <= m["n"]
        assert bool(m["full_chain"]) == (m["width"] == m["n"])
        assert m["optimum"] <= m["fit"] + 1.0e-8
        assert abs(m["pre"] - m["post"]) <= m["compression"] + 1.0e-8
        if r["target"] == "oracle":
            assert abs(m["pre"] - m["fit"]) < 1.0e-8
            if r["incoming"] == "exact":
                assert abs(m["optimum"] - m["best_exact"]) < 1.0e-7
        if not peeling:
            assert m["fit"] <= scores.get(key, np.inf) + 1.0e-9
            scores[key] = m["fit"]
    print(dest.name, len(rows), "rows checked")


def check_online():
    with (DATA / "circuit_online.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = {(r["case"], int(r["event"]), r["incoming"]) for r in rows}
    assert len(rows) == 20 and keys == {
        (c, e, k)
        for c in ("9bhalf", "9dhalf")
        for e in (1, 2, 3, 23, 24)
        for k in ("online", "exact")
    }
    assert sum(int(r["full_chain"]) for r in rows if r["incoming"] == "online") == 8
    for r in rows:
        assert float(r["optimum"]) <= float(r["pre"]) + 1.0e-8
        assert abs(float(r["pre"]) - float(r["post"])) <= float(r["compression"]) + 1.0e-9
        assert float(r["replay_gap"]) < 1.0e-9
        assert float(r["peak_gate_defect"]) < 2.0e-10
        assert (int(r["width"]) == int(r["n"])) == bool(int(r["full_chain"]))
    print("circuit_online.csv", len(rows), "rows checked")


def small():
    rng = np.random.default_rng(497)
    x = rng.normal(size=(4**4, 4))
    x /= norm(x)
    g = Gate(1, np.linalg.qr(rng.normal(size=(16, 16)))[0])
    full = np.kron(np.eye(4), np.kron(g.u, np.eye(4)))
    y = apply([g], x)
    assert norm(y - full @ x) < 1.0e-12
    assert norm(apply([g], y, True) - x) < 1.0e-12
    assert optimum(x, y) < 1.0e-12
    for z, r in circuit(x, y, 4, (2, 4), size=2):
        assert norm(z - y) < norm(x - y)
    for z, r in schmidt(x, y, 4, (3,)):
        assert norm(z - y) < 1.0e-9
    z, r = truncate(y, 5, 0.0001, 16)
    assert norm(z - y) < 1.0e-10
    print("Small circuit checks passed")


def main():
    small()
    if "run" in sys.argv:
        scratch = WORK / "circuits"
        for peel, table in ((False, BASIC), (True, PEEL)):
            for case, events in table.items():
                dest = scratch / ((case[:-4] + "peel" if peel else case) + ".csv")
                cmd = [
                    sys.executable,
                    "-Bm",
                    __package__ + ".circuit_probe",
                    str(dest),
                    case,
                    *map(str, events),
                ]
                subprocess.run(cmd + (["--peel"] if peel else []), check=True)
            collect(scratch, peel)
    elif "data" in sys.argv:
        check(DATA / "circuit.csv", False)
        check(DATA / "circuit_schmidt.csv", True)
        check_online()


if __name__ == "__main__":
    main()
