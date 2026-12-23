"""Regrade the bank ledger from its tracked files without invoking S-II-P."""

import csv
from hashlib import sha256
from itertools import product
import json
import math
import sys

from .build import HERE, INDEX, TC, holdout, specs, start, widths
from .cores import FOLDER, frozen, restore
from .scan import PARAMETERS, TIMES, selection


def load(name):
    return json.loads((HERE / f"{name}.json").read_text())


def close(x, y, eta=1.0e-11):
    assert abs(x - y) < eta, (x, y)


def valid(measure):
    assert 0 < measure["rss"] < 2048 and 0 < measure["cpu"] and 0 < measure["wall"] < 600


def geometry(n, d, m):
    j = m["j"]
    assert 0 <= j <= n - d
    last = math.log(2)
    for w in widths(n):
        assert m[f"left{w}"] == start(n, j, d, w)
        value = m[f"L{w}"]
        assert -1e-10 < value < last + 1e-10
        last = value


def scan_check(bank):
    digest = (HERE / "scan.sha256").read_text().split()[0]
    assert sha256((HERE / "scan.py").read_bytes()).hexdigest() == digest
    doc = load("scan")
    valid(doc)
    grid = doc["grid"]
    assert [(r["v"], r["t"], r["j"]) for r in grid] == list(
        product(PARAMETERS, TIMES, range(0, 7, 2))
    )
    for r in grid:
        assert r["n"] == 9
        close(r["p"], 1 - math.exp(-r["t"]))
        geometry(9, 3, r)
    assert selection(grid) == doc["chosen"]
    for key, row in doc["chosen"].items():
        r = bank[key]
        for col in row:
            close(r.get(col, r["maps"][0].get(col)), row[col])


def plan(records, blind):
    intended = dict(holdout() if blind else specs())
    for key, params in intended.items():
        r = records[key]
        n, v, t, kind, j, *angle = params
        assert tuple(r[k] for k in ["n", "v", "t", "kind", "j"]) == params[:5]
        assert r.get("theta", 0) == (angle or [0])[0]
        assert n in (7, 9) and len(r["bonds"]) == n - 1
        assert all(0 < b <= 4 ** min(i, n - i) for i, b in enumerate(r["bonds"], 1))
        assert r["d"] == (2 if kind == "interior" else 3)
        close(r["p"], (1 - math.exp(-0.25)) / 2 if kind == "interior" else 1 - math.exp(-t))
        if t == TC:
            assert r["p"] == 0.5
        assert [m["j"] for m in r["maps"]] == (list(range(0, n - 2, 2)) if kind == "layer" else [j])
        for m in r["maps"]:
            geometry(n, r["d"], m)
        for w in widths(n):
            vals = [m[f"L{w}"] for m in r["maps"]]
            assert r[f"L{w}"] == (vals if kind == "layer" else vals[0])
        assert all(len(bytes.fromhex(r[k])) == 32 for k in ("hash", "rho_hash"))
        assert 0 <= r["gap"] < 1e-10 and 0 <= r["residue"] < 1e-10 and r["size"] > 0
        times = [r[k] for k in ("preparation", "loss_time", "serialization", "load")]
        assert min(times) > 0 and sum(times) < 600 and 0 < r["cpu"] and 0 < r["rss"] < 2048
    return intended


def check_replay(records):
    keys = dict(specs())
    exact = {k for k in keys if frozen(k)}
    assert len(exact) == 27 and {p.stem for p in FOLDER.glob("*.gz")} == exact
    for k in exact:
        restore(k, records[k])
    for label in ("first_replay", "replay"):
        item = load(label)
        valid(item)
        rows = item["rows"]
        assert [r["key"] for r in rows] == (["s9v0.5"] if label == "first_replay" else list(keys))
        for r in rows:
            k = r["key"]
            assert 0 <= r["signed_difference"] < 1e-10
            assert r["same_cores"] == (r["hash"] == records[k]["hash"])
            if k in exact and label == "replay":
                assert r["same_cores"] and r["signed_difference"] == 0


def checks(records, keys, blind):
    logs = load("validation_holdout" if blind else "validation")
    checked = []
    for group in logs:
        valid(group)
        for q in group["checks"]:
            k = q["key"]
            r = records[k]
            assert (r["n"], r["v"]) == (group["n"], group["v"])
            assert 0 <= q["density"] < 1e-10 and 0 <= q["loss"] < 1e-10
            assert 0 <= q["input"] <= q["reference"] < 2e-6
            assert len(r["maps"]) + 1 == q["endpoints"]
            assert len(r["maps"]) * len(widths(r["n"])) == q["windows"]
            checked.append(k)
    assert sorted(keys) == sorted(checked)
    label = "rank_holdout" if blind else "rank"
    stats = load(label)
    valid(stats)
    with (HERE / f"{label}.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = [(k, m) for k in keys for m in records[k]["maps"]]
    assert len(rows) == stats["rows"] == len(expected)
    for q, (key, m) in zip(rows, expected):
        r = records[key]
        assert q["key"] == key and int(q["j"]) == m["j"]
        for col in ("n", "v", "t", "p"):
            close(float(q[col]), r[col])
        for w in widths(r["n"]):
            close(float(q[f"L{w}"]), m[f"L{w}"])
        for col in ("input", "target", "update", "velocity"):
            assert 0 < int(q[col]) <= 4 ** (r["n"] // 2)
        for col in ("norm_update", "norm_velocity", "supported_ratio"):
            assert 0 < float(q[col]) < math.inf
        assert 0 <= float(q["omitted"]) < 1.0000001
    return len(rows)


def audit(with_holdout):
    if not __debug__:
        raise RuntimeError("Require assertions")
    bank = json.loads(INDEX.read_text())
    scan_check(bank)
    keys = plan(bank, False)
    assert len(keys) == 73
    count = checks(bank, keys, False)
    check_replay(bank)
    assert sum(k.startswith("i7") and bank[k]["L4"] >= 0.1 for k in keys) == 14
    close(bank["s9v0.5"]["L4"], 0.265444, 1e-6)
    close(bank["s9v0.5"]["L6"], 0.144818, 1e-6)
    close(bank["i9v1.4t0.85"]["L4"], 0.097375, 1e-6)
    if with_holdout:
        extra = plan(bank, True)
        count += checks(bank, extra, True)
        keys.update(extra)
    assert set(keys) <= set(bank) <= set(dict(specs())) | set(dict(holdout()))
    print("Independent small bank", len(keys), "roots", count, "finite maps, 27 exact MPO archives")
    return len(keys), count


if __name__ == "__main__":
    audit("--holdout" in sys.argv)
