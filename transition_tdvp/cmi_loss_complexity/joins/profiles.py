"""Offline dimension check against digests of submitted numerical inputs."""

import sys
import threading
from pathlib import Path

from .run import DATA, cases, prepare, digest, save, load_rows, watchdog
from .contrast import matched


def profiles(out):
    grid = {
        int(row["case"]): row for row in load_rows(out / "grid.csv.gz") if row["arm"] == "ranked"
    }
    rows = []
    for pair in matched():
        for i in pair:
            n, v, t, p, _ = list(cases())[i]
            _, _, y, _ = prepare(n, v, t, p)
            h = digest([(0.0, y)])
            assert grid[i]["input_hash"] == h
            rows.append(
                dict(case=i, input_hash=h, bonds=" ".join(str(a.shape[-1]) for a in y[:-1]))
            )
    save(out / "profiles.csv", rows)


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    profiles(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)
