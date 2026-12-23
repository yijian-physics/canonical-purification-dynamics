"""Fresh replay of the frozen interior protocol with unchanged comparators."""

from pathlib import Path
import argparse
import threading
from ...cmi_loss_complexity import field, interior as old

HERE = Path(__file__).resolve().parent


def grid():
    for n in [9, 7, 5]:
        for v, t, p, kind in old.cases(n, True):
            if kind == "main":
                yield n, v, t, p, kind
    for v, ts in [
        (1.2, [0.8, 0.85, 0.9, 0.95]),
        (1.4, [0.75, 0.8, 0.85, 0.9, 0.95]),
        (1.6, [0.75, 0.8, 0.85]),
    ]:
        for t in ts:
            yield 7, v, t, 0.0, "high"
    yield from field.grid()
    for p in (0.0, 0.5):
        yield 7, 64.0, 1 / 64, p, "transient"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("shard", type=int)
    p.add_argument("parts", type=int)
    args = p.parse_args()
    threading.Thread(target=old.watchdog, daemon=True).start()
    frozen = old.verify()
    for i, row in enumerate(grid()):
        # Vary the assignment of p's across clocks to distribute expensive calls.
        path = args.out / "base" / (old.label(*row) + ".json.gz")
        if (i + i // 8) % args.parts != args.shard or path.exists():
            continue
        result = old.trial(*row, frozen, bool(i % 2))
        result["baseline_source"] = old.sha(Path(__file__).read_bytes())
        old.write(path, result)
        print(i, row, result["ranked"]["status"], result["rss"], flush=True)


if __name__ == "__main__":
    main()
