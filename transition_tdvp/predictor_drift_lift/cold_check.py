"""Development only, using the previously released main and high-loss labels."""

import sys, json, threading
from .replicate import HERE
from .solver import Lift
from ..adaptive_support_bond_lift.isolated.audit import load
from ..adaptive_support_bond_lift.isolated.baseline import src, measure, observe, old


def panel():
    for rec in load():
        n, v, t, p, kind = rec["row"]
        if kind not in ("main", "high"):
            continue
        if n > 7 and rec["windows"]["4"]["L"] > 1e-4:
            continue
        y, j, ops, _, refs = src.prepare(rec["row"], None)
        path, m, g = measure(lambda: Lift(n, y=y), y, j, ops)
        o = src.Observer(rec["row"], j, ops, y, refs)
        observe(o, path, m, g)
        b = rec["methods"]["joint"]
        yield dict(
            row=rec["row"],
            id=rec["i"],
            low=rec["windows"]["4"]["L"] <= 1e-4,
            base=b["post"],
            new=m["post"],
            pre=m["pre"],
            prior=b["pre"],
            seconds=m["seconds"],
            width=m["width"],
            r=m["chosen_r"],
        )


if __name__ == "__main__":
    threading.Thread(target=old.watchdog, daemon=True).start()
    with (HERE / ("development-cold" + sys.argv[1] + ".jsonl")).open("w") as f:
        for r in panel():
            print(json.dumps(r), file=f, flush=True)
            if r["base"] < 0.009998 <= r["new"]:
                print(r, flush=True)
