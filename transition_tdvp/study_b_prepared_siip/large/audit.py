"""Validate physical bank metadata, regenerate CSVs and optionally verify loaded tensors."""

import csv
import io
import json
import math
import sys

import numpy as np

from . import HERE, TC, core, guess, model, probability, record, sample
from . import certificate as cert
from .geometry import change, start


def close(a, b):
    assert abs(a - b) < 1.0e-12, (a, b)


def table(name, rows, write):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p = HERE / name
    if write:
        p.write_text(buf.getvalue())
    else:
        assert p.read_text() == buf.getvalue(), p


def lower(data):
    loss = data["loss"]
    for w in [4, 6, 8]:
        ref = loss[str(w)]
        assert ref["left"] == start(data["n"], 2, 3, w)
        best = max(row["gain"] - row["error"] for k, row in loss.items() if int(k) > w)
        close(ref["lower"], max(0, best - ref["gain"] - ref["error"]))


def bounds():
    by_n = {}
    for p in sorted((HERE / "bounds").glob("*.json")):
        q = json.loads(p.read_text())
        assert q["complete"] and q["t"] == TC and q["v"] == 0.5
        assert len(q["ledger"]) == q["steps"]
        assert q["wall"] < 600 and q["rss"] < 2048
        s = 2e-12
        for z in q["ledger"]:
            a = z["rows"]
            assert len(a) <= 40 and all(min(r) >= 0 for r in a)
            close(z["inc"], sum(r[0] + r[1] for r in a) + a[-1][2])
            assert max(max(r[3:]) for r in a) <= q["cap"]
            s += z["inc"]
        close(q["trace"], 2 ** (q["n"] // 2) * s)
        lower(q)
        best = by_n.get(q["n"])
        if best is None or q["trace"] < best["trace"]:
            by_n[q["n"]] = q
    assert set(by_n) == {17, 25}
    return by_n


def transfer33(short, w):
    # Left physical marginals up to and including site seven need only four cells.
    assert short["n"] == 25 and short["v"] == 0.5 and short["t"] == TC
    eps = (2 * abs(short["v"]) * TC) ** 9 / math.factorial(9)
    q = short["loss"]
    assert q[str(w)]["left"] + w <= 8
    val = lambda i: q[str(i)]["gain"]
    err = lambda i: q[str(i)]["error"] + 2 * change(eps / 2, i)
    return max(0.0, val(8) - err(8) - val(w) - err(w))


def traced_radius(k):
    raw = json.loads((HERE / "sectors" / f"k{k}.json").read_text())
    assert raw["done"] == k and raw["source"] == cert.SOURCE
    assert raw["wall"] < 600 and raw["rss"] < 2048
    src = json.loads((HERE / "bounds" / (cert.SOURCE + ".json")).read_text())
    close(raw["trace_rad"], src["trace"])
    rows = np.asarray(raw["rows"])
    assert len(rows) == 3**k * 2 ** (8 - k) + int(k == 0)
    dim, neg, d, projected, skew, trace = rows.sum(0)
    assert dim == 4**8 and abs(trace - 1) < raw["trace_rad"] and skew < 1.0e-20
    assert projected <= 1 + 1e-8 and min(neg, d, projected) >= 0
    close(neg, raw["negative"])
    close(d, raw["squared"])
    close(projected, raw["projected"])
    close(raw["raw"], math.sqrt(max(0, 1.0 - projected) + d + 1.0e-12))
    radius = raw["physical_cut"] + raw["raw"] + math.sqrt(raw["trace_rad"] + neg)
    close(radius, cert.radius(k))
    return radius, raw["wall"]


def verify(y, bonds, h):
    from . import digest

    assert digest(y) == h
    assert [z.shape[-1] for z in y[:-1]] == bonds
    e = np.ones((1, 1))
    for z in y:
        assert z.shape[1] == 4
        a = z.reshape(-1, z.shape[2])
        e = a.conj().T @ (e @ z.reshape(len(e), -1)).reshape(-1, z.shape[2])
    assert abs(e.item() - 1.0) < 1.0e-8


def run(write=False, inputs=False):
    if not __debug__:
        raise RuntimeError("enable assertions")
    states = []
    loss = []

    def append(meta, row, eps, method, cost, delta=None):
        n = meta["n"]
        assert len(row["hash"]) == 64 and len(row["bonds"]) == n - 1
        assert min(row["serialization"], row["load"], cost) > 0
        states.append(
            dict(
                n=n,
                v=meta["v"],
                clock=model.TIMES.index(meta["t"]),
                t=meta["t"],
                done=row["done"],
                hash=row["hash"],
                bond=max(row["bonds"]),
                radius=eps,
                tier=method,
                seconds=cost,
                serialization=row["serialization"],
                load=row["load"],
                disagreement=delta,
            )
        )

    for n, vs, clocks in [
        (11, [0.5, 1.4], range(12)),
        (13, [0.5, 1.4], [5, 6, 7]),
        (15, [0.5], [5, 6, 7]),
    ]:
        for v in vs:
            for k in clocks:
                t = float(model.TIMES[k])
                a = record(n, v, t)
                assert (a["n"], a["v"], a["t"], a["p"]) == (n, v, t, probability(t))
                assert len(a["maps"]) == n // 2 and len(a["states"]) == n // 2 + 1
                if "paused" in a:
                    stop = a["paused"]
                    assert n == 15 and 0 <= stop["done"] <= 7
                    assert a["wall"] > 600 and stop["seconds"] + a["propagation"] > 600
                    assert a["wall"] - stop["seconds"] < 600 and stop["rss"] < 2048
                    if stop["cpu"] is None:
                        assert k == 7 and stop["done"] == 6
                        close(
                            float((HERE / "paused.txt").read_text().splitlines()[-1].split()[-2]),
                            stop["seconds"],
                        )
                    else:
                        assert stop["cpu"] > 0
                else:
                    assert a["wall"] < 600
                assert a["rss"] < 2048 and len(a["spin_hash"]) == 64
                m = n // 2
                steps = a["steps"]
                _, degree, tail = core.degree(m, v, t / steps, 1.0e-15 / steps)
                assert degree == a["degree"]
                e = steps * tail * np.exp((steps - 1) * tail)
                assert abs(a["density_rad"] - e) < 1e-24
                for i, row in enumerate(a["states"]):
                    assert row["done"] == i
                    close(row["root_rad"], np.sqrt(e * 2**m + row["negative"]))
                    close(row["radius"], row["root_rad"] + row["physical_cut"] + row["compact_cut"])
                    assert 0 < row["radius"] < 0.001
                    if inputs:
                        verify(sample(n, v, t, i)[0], row["bonds"], row["hash"])
                    append(a, row, row["radius"], "Taylor", row["root"])
                for i, row in enumerate(a["maps"]):
                    assert row["j"] == 2 * i
                    close(row["gain"], a["states"][i + 1]["entropy"] - a["states"][i]["entropy"])
                    for w in (4, 6, 8):
                        assert row[f"left{w}"] == start(n, 2 * i, 3, w)
                        value, err = row[f"L{w}"], row[f"e{w}"]
                        assert -err <= value <= np.log(2) + err and err > 0
                        loss.append(
                            dict(
                                n=n,
                                v=v,
                                k=k,
                                j=2 * i,
                                width=w,
                                loss=value,
                                radius=err,
                                lower=max(0, value - err),
                                tier="Taylor",
                            )
                        )
    estimates = bounds()
    for n in [17, 25, 33]:
        q = guess.record(n, 0.5, TC)
        assert q["n"] == n and q["p"] == 0.5
        assert len(q["states"]) == (9 if n == 17 else 3)
        for i, row in enumerate(q["states"]):
            assert row["done"] == i and row["radius"] is None
            assert row["wall"] < 600 and row["rss"] < 2048
            if inputs:
                verify(guess.sample(n, 0.5, TC, i)[0], row["bonds"], row["hash"])
            eps, cost = traced_radius(i) if n == 17 else (None, 0.0)
            append(
                q,
                row,
                eps,
                "sectors" if eps is not None else "convergence",
                cost + row["seconds"],
                row["delta"],
            )
        for w in (4, 6, 8):
            b = estimates[n]["loss"][str(w)]["lower"] if n < 33 else transfer33(estimates[25], w)
            if w < 8:
                assert b > 0.1
            loss.append(
                dict(
                    n=n,
                    v=0.5,
                    k=6,
                    j=2,
                    width=w,
                    loss=None,
                    radius=None,
                    lower=b,
                    tier="TT bound" if n < 33 else "boundary transfer",
                )
            )
    table("states.csv", states, write)
    table("loss.csv", loss, write)
    print(
        "Prepared states",
        len(states),
        "loss measurements",
        len(loss),
        "max 17-site allowance",
        max(r["radius"] for r in states if r["n"] == 17),
    )


if __name__ == "__main__":
    run("--write" in sys.argv, "--inputs" in sys.argv)
