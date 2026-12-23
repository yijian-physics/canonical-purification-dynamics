"""Additional offline ablation, without changing or replacing any scored exposure."""

import json, threading, gzip
from time import perf_counter as tick
from statistics import median
from .isolated import audit, observer
from .isolated.baseline import src, old
from .replicate import save, HERE
from .solver import propose


def plain(*args):
    return propose(*args, alpha=1.0, balance=0.0)


def unblended(*args):
    return propose(*args, alpha=0.0, balance=1.0)


def study():
    out = []
    for r in audit.load():
        if "fixed" not in r:
            continue
        t = tick()
        row = r["row"]
        y, j, ops, _, refs = src.prepare(row, r["seed"])
        assert src.digest(y) == r["digest"]
        o = src.Observer(row, j, ops, y, refs)
        a = observer.compare(o, y, j, ops, plain)
        b = observer.compare(o, y, j, ops, unblended)
        q = r["fixed"]["gauge"]
        assert (
            abs(q["best"] - a["best"]) < 1e-9
            and abs(a["adaptive"]["pre"] - q["adaptive"]["pre"]) < 1e-9
        )
        out.append(
            dict(
                i=r["i"],
                digest=r["digest"],
                eligible=audit.eligible(r),
                base=q["adaptive"],
                linear=a["joint"],
                balance=b["joint"],
                joint=q["joint"],
                best=q["best"],
                observer=tick() - t,
                rss=old.rss(),
            )
        )
    return out


def check():
    rows = json.load(gzip.open(HERE / "linear.json.gz"))
    ref = [r for r in audit.load() if "fixed" in r]
    assert len(rows) == len(ref) == 84
    for r, x in zip(rows, ref):
        assert r["digest"] == x["digest"] and r["i"] == x["i"]
        assert r["eligible"] == audit.eligible(x) and r["rss"] < 2048 and r["observer"] > 0
        q = x["fixed"]["gauge"]
        assert r["base"] == q["adaptive"] and r["joint"] == q["joint"]
        for a in ("base", "linear", "balance", "joint"):
            v = r[a]
            assert abs(v["pre"] ** 2 - v["inside"] ** 2 - v["outside"] ** 2) < 1e-8
            assert (
                abs(v["numerical"] ** 2 - v["training"] ** 2 - v["target"] ** 2 - v["cross"]) < 1e-9
            )
            assert v["pre"] >= q["best"] - 1e-8 and v["defect"] < 1e-8
    for subset in [[r for r in rows if r["eligible"]], rows[:12]]:
        for k in ("base", "linear", "balance", "joint"):
            print(
                len(subset),
                k,
                *[
                    round(median(x[k][y] for x in subset), 7)
                    for y in ("target", "training", "outside", "pre")
                ],
            )


if __name__ == "__main__":
    import sys

    if "--run" in sys.argv:
        threading.Thread(target=old.watchdog, daemon=True).start()
        save(HERE / "linear.json.gz", study())
    check()
