"""Fresh measurements with the unchanged published code, no write to prior archives."""

from pathlib import Path
import json, gzip, threading, sys
from ..adaptive_support_bond_lift import mesh as pub, interior

HERE = Path(__file__).resolve().parent


def save(f, rec):
    raw = json.dumps(
        rec, default=lambda a: a.item(), allow_nan=False, separators=(",", ":")
    ).encode()
    f.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))


if __name__ == "__main__":
    threading.Thread(target=pub.m.watchdog, daemon=True).start()
    folder = HERE / "reproduction"
    folder.mkdir(exist_ok=True)
    if not (folder / "interiors.json.gz").exists():
        high = [interior.one(r) for r in interior.read() if r["row"][-1] == "high"]
        save(folder / "interiors.json.gz", high)
        for key in ["train", "delta", "outside", "best", "pre"]:
            print(key, min(x[key] for x in high), max(x[key] for x in high))
    for i in list(map(int, sys.argv[1:])) or [1, 3, 0, 2, *range(4, 10)]:
        f = folder / f"{i}.json.gz"
        if f.exists():
            continue
        a = pub.run(i, "joint")
        s = a["sequence"]
        b = s[-1]
        rss = sum(x["inc"] ** 2 for x in s) ** 0.5
        print(
            i,
            a["seconds"],
            len(s),
            b["continuous"],
            b["splitting"],
            b["uncut"],
            rss,
            1 - (rss / b["uncut"]) ** 2,
            flush=True,
        )
        save(f, a)
