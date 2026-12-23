"""Post-freeze locality diagnostic for the V=3.25 wide controls that reach site seven."""

from hashlib import sha256
from pathlib import Path
import argparse
import os
import subprocess
import sys
import threading
from unittest.mock import patch

from . import baseline as b, frames as geom, run
from .baseline import HERE, old, obs

ARMS = ("46", "joint", "68", "wide", "ranked")


def source():
    return dict(run.source(), outer=sha256(Path(__file__).read_bytes()).hexdigest())


def launch(seed):
    base = {}
    identity = source()
    with patch.object(obs, "INTERACTION", geom.MATCH):
        for f, d, ops, prep, err in geom.frames("far9", "preserve", seed):
            if d not in (0, 16):
                continue
            start = old.tick()
            o = obs.Observe(f, base)
            info = geom.initial(o)
            digest = old.digest(f.raw)
            common = f.observation + old.tick() - start
            rows = []
            for label in ARMS:
                path, g, r = run.trials(label, f.raw, f.j)
                stamp = old.tick()
                if g is not None:
                    if label == "46":
                        r.update(o.fit(r, g))
                        o.queries.clear()
                    else:
                        r.update(run.diagnose(o, r, g))
                if label not in b.BASE:
                    options = r["entry"]["trials"] if g is not None else r["failed"][-1]["trials"]
                    r.update(windows={str(t["w"]): f.geometry(t["w"]) for t in options})
                rows.append(
                    b.result(r, path, o, digest, prep, 2.0e-6 + 2.0e-8 + err, stamp, common)
                )
                del path, g
            print(seed, d, [(r["arm"], r["decision"]) for r in rows], flush=True)
            yield b.record(
                "pad",
                "far9",
                "preserve",
                seed,
                f,
                d,
                ops,
                prep,
                err,
                digest,
                o,
                rows,
                identity,
                info,
            )


def main():
    assert all(
        os.environ[k] == "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    )
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, nargs="?")
    p.add_argument("--pack", action="store_true")
    a = p.parse_args()

    def dest(seed):
        return old.destination("pad", seed, a.out)

    if a.pack:
        old.write(HERE / "pad.jsonl.gz", (s for seed in geom.SEEDS for s in old.read(dest(seed))))
    elif a.seed is not None:
        threading.Thread(target=old.watchdog, daemon=True).start()
        old.write(dest(a.seed), launch(a.seed))
    else:
        for seed in geom.SEEDS:
            if not dest(seed).is_file():
                subprocess.run(
                    [sys.executable, "-Bu", "-m", __spec__.name, str(a.out), str(seed)], check=True
                )


if __name__ == "__main__":
    main()
