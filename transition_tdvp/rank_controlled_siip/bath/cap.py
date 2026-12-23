"""Short-time control varying the B cap only on the cap-eight A input."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from ...compact_siip import scaling
from . import layer
from .layer import digest, protocol, ref


def run(caps, cap, strict, out):
    layer.threads()
    n, t = 17, 0.01
    steps = ref.read(caps / "8" / "steps.csv")
    (point,) = [r for r in steps if float(r["t"]) == t]
    with np.load(caps / "8" / f"y{point['i']}.npz") as data:
        assert data["t"].item() == t
        y = [data[f"arr_{i}"] for i in range(n)]
    assert ref.digest([(t, y)]) == point["digest"]
    root = out / f"cap_{cap}_{int(strict)}"
    root.mkdir(exist_ok=False, parents=True)
    policy = scaling.Policy(cap=cap, **({"inexact": 0.0} if strict else {}))
    layer.run_b(root, y, t, 60, scaling.expose, policy)
    (root / "context.json").write_text(
        json.dumps(
            dict(
                driver=digest(__file__),
                solver=digest(scaling.__file__),
                layer=digest(layer.__file__),
                policy=asdict(policy),
                a=point["digest"],
                rss=protocol.rss(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("caps", type=Path)
    p.add_argument("--cap", type=int, default=8)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--out", type=Path, default=layer.DATA)
    run(**vars(p.parse_args()))
