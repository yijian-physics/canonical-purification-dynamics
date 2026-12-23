"""Supplemental loss search. Keep main observations separate."""

from .interior import cases, trial, verify, label, OUT, write, watchdog, threading


def grid():
    old = {(v, t, p) for v, t, p, k in cases(7)}
    for vs, ts, ps in [
        ([0.8, 1.0, 1.2, 1.4, 1.6], [i / 20 for i in range(12, 23)], [0.0, 0.05]),
        ([4.0, 6.0, 8.0, 12.0], [0.125, 0.2, 0.25, 0.375], [0.0, 0.5]),
    ]:
        for v in vs:
            for t in ts:
                for p in ps:
                    if (v, t, p) not in old:
                        yield v, t, p, "refined"


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    identity = verify()
    for k, row in enumerate(grid()):
        path = OUT / (label(7, *row) + ".json.gz")
        if path.exists():
            continue
        x = trial(7, *row, identity, k % 2)
        write(path, x)
        print(k, row, x["windows"]["4"]["L"], x["ranked"]["status"], x["rss"], flush=True)
