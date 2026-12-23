"""Versioned replay driver. Only inject numerical policy class and validation seed."""

import argparse
import threading
from . import local as refined, connected as experiment
from .connected import DATA, digest, load, save, watchdog, HERE

SEED = 1031837


def launch(args):
    experiment.SEED = SEED
    experiment.Policy = refined.Policy
    experiment.Adaptive = refined.Adaptive
    experiment.run(args)
    path = DATA / args.group / ((args.tag or f"{args.n}_{args.v}_{args.arm}") + ".json.gz")
    result = load(path)
    result.update(
        revision=digest(HERE / "revision.sha256"),
        adapter=digest(__file__),
        seed=SEED if args.rotated else None,
    )
    save(path, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int)
    p.add_argument("v", type=float)
    p.add_argument("arm", nargs="?", default="new")
    p.add_argument("--group", default="final")
    p.add_argument("--tag")
    p.add_argument("--rotated", action="store_true")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--end", type=float, default=1.2)
    threading.Thread(target=watchdog, daemon=True).start()
    launch(p.parse_args())
