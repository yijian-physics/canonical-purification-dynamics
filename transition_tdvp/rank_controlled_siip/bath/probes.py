"""Replay ordered bath channels on the original stress solver's own A states."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from ...compact_siip import adaptive, scaling
from . import layer
from .layer import digest, protocol, ref


def choose(arm):
    if arm == "base":
        return scaling
    from ...compact_siip import ranked

    return ranked


def stress_dir(spins, n):
    return spins / f"stress_candidate_{n}_0.5_0"


def run(arm, n, spins, cache, seconds, out):
    layer.threads()
    solver = choose(arm)
    policy = solver.Policy()
    if seconds == 240:
        assert n == 17
    source = stress_dir(spins, n)
    rows = ref.read(source / "steps.csv.gz")
    root = out / f"{arm}_{n}_{seconds}"
    root.mkdir(parents=True, exist_ok=False)
    context = json.loads((source / "run.json").read_text())
    assert context["solver"] == solver.__name__ and context["policy"] == asdict(policy)
    files = {mod.__name__: digest(mod.__file__) for mod in (layer, protocol, ref, solver, adaptive)}
    path = cache / f"scaling-stress-candidate-{n}"
    ledger = []
    for j, entry in enumerate(rows):
        t = float(entry["t"])
        if t > max(layer.CLOCKS):
            break
        with np.load(path / f"a_{j}.npz") as data:
            assert t == data["t"].item()
            y = [data[f"arr_{i}"] for i in range(n)]
        (rec,) = layer.observe([(t, y)], 0.0, -1)
        assert (
            entry["digest"] == rec["digest"] and abs(float(entry["error"]) - rec["error"]) < 1.0e-9
        )
        rec.update(idx=j, elapsed_s=entry["elapsed_s"] or 0.0)
        ledger.append(rec)
        if t not in layer.CLOCKS or (seconds == 240 and t != 0.01):
            continue
        layer.run_b(root / str(t), y, t, seconds, solver.expose, policy)
    protocol.save(root / "a.csv", ledger)
    (root / "context.json").write_text(
        json.dumps(
            dict(
                driver=digest(__file__),
                files=files,
                solver=solver.__name__,
                arm=arm,
                n=n,
                budget=seconds,
                policy=asdict(policy),
                rss=protocol.rss(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("base", "new"))
    p.add_argument("n", type=int, choices=(17, 33, 65))
    p.add_argument("--spins", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--seconds", type=int, choices=(60, 120, 240), default=60)
    p.add_argument("--out", type=Path, default=layer.DATA)
    run(**vars(p.parse_args()))
