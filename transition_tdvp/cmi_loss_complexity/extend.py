"""Full N=9 main grid extension. Keep the initial balanced attempts unchanged."""

import sys, threading
from .interior import cases, label, read, write, verify, trial, watchdog, OUT

if __name__ == "__main__":
    part = int(sys.argv[1])
    assert part in (0, 1)
    threading.Thread(target=watchdog, daemon=True).start()
    identity = verify()
    base = set(cases(9))
    for k, row in enumerate(r for r in cases(9, True) if r not in base and r[-1] == "main"):
        path = OUT / (label(9, *row) + ".json.gz")
        if k % 2 != part or path.exists():
            continue
        x = trial(9, *row, identity, k % 2)
        write(path, x)
        print(k, row, x["ranked"]["status"], x["rss"], flush=True)
