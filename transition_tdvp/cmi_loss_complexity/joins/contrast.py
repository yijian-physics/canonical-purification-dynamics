"""Post-grid, alternating fresh-process timing across two physical probabilities."""

from pathlib import Path
import sys, subprocess
import threading
from .run import DATA, cases, evaluate, manifest, watchdog, save, load_rows


def matched():
    pairs = {}
    for i, (n, v, t, p, schedule) in enumerate(cases()):
        if t == 0.01 and p in (0, 0.5) and not schedule:
            pairs.setdefault((n, v), {})[p] = i
    return [(r[0], r[0.5]) for r in pairs.values()]


def repeat(out):
    path = out / "contrast.csv.gz"
    rows = load_rows(path)
    done = {(int(r["case"]), int(r["rep"])) for r in rows}
    for rep in range(3):
        for j, pair in enumerate(matched()):
            for i in pair if (j + rep) % 2 == 0 else pair[::-1]:
                if (i, rep) in done:
                    continue
                scratch = out / "contrast-one.csv.gz"
                subprocess.run(
                    [
                        sys.executable,
                        "-Bu",
                        "-m",
                        __package__ + ".contrast",
                        str(out),
                        str(i),
                        str(rep),
                    ],
                    check=True,
                )
                (row,) = load_rows(scratch)
                assert int(row["case"]) == i and int(row["rep"]) == rep
                rows.append(row)
                tmp = out / "contrast.tmp.gz"
                save(tmp, rows)
                tmp.replace(path)
                scratch.unlink()


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    if len(sys.argv) == 4:
        threading.Thread(target=watchdog, daemon=True).start()
        i, rep = map(int, sys.argv[2:])
        rows = list(evaluate(i, list(cases())[i], ["ranked"], rep, manifest()))
        save(out / "contrast-one.csv.gz", rows)
    else:
        repeat(out)
