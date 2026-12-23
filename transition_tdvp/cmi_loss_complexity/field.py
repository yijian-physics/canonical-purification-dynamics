"""Supplemental strong coupling probes at finite times."""

from .interior import OUT, trial, verify, label, write, threading, watchdog


def grid():
    for n in [5, 7, 9]:
        for v in [16.0, 24.0, 32.0, 64.0, 128.0] if n < 9 else [32.0, 64.0]:
            for t in [0.2, 0.5, 1.0] if n < 9 else [0.2]:
                for p in (0.0, 0.5):
                    yield n, v, t, p, "field"


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    identity = verify()
    for i, row in enumerate(grid()):
        path = OUT / (label(*row) + ".json.gz")
        if path.exists():
            continue
        x = trial(*row, identity, i % 2)
        write(path, x)
        print(row, x["windows"]["4"]["L"], x["ranked"]["status"], x["rss"], flush=True)
