"""Separate first-trial conditioning replay. No feedback to ranked."""

import threading
from .interior import read, ref, now, HERE, ritz, matrix_to_mpo, sha, rss, watchdog
from .audit import records
from ..dynamical_markov.lift_run import save


def run():
    rows = []
    for r in records():
        if r["n"] != 9 or r["kind"] != "main":
            continue
        start = now()
        a = ref.bath_layer(ref.rho(9, r["v"], r["t"]), r["p"])
        cores = matrix_to_mpo(ref.root(a), 9).tensors
        h = sha(b"".join(x.tobytes() for x in cores))
        assert r["digest"] == h
        d = ritz(cores, 3)
        rows.append(
            dict(
                v=r["v"],
                t=r["t"],
                p=r["p"],
                digest=h,
                dim=d["dim"],
                ratio=d["ratio"],
                lo=min(d["ritz"]),
                hi=max(d["ritz"]),
                seconds=now() - start,
                rss=rss(),
            )
        )
        if len(rows) % 8 == 0:
            save(HERE / "conditioning.csv", rows)
            print(len(rows), rss(), flush=True)


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    run()
