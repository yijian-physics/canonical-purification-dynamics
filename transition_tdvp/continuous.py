"""Follow a root through opening and subsequent dynamics to t=0.5."""
import argparse
import json
from pathlib import Path

import numpy as np

from .benchmarks import get_model, score
from .evolution import Settings, advance_root, initial_pair, matrix, psd_root


def trajectory(name, method, chi, steps):
    n = 4
    model = get_model(name, n, None)
    times = np.geomspace(.001, .5, steps+1)
    # Geometric spacing bounds the relative change in time near onset. Each
    # interval uses the physical-time midpoint, exactly as in the window grid.
    cfg = Settings(method, chi)
    saved = []
    def observe(x, info):
        s = score(model, info["time"], matrix(x), chi)
        saved.append(dict(time=info["time"], cp_error=s["cp_error"], chi_error_floor=s["chi_error_floor"],
                          cmi_error_max=s["cmi_error_max"], negative_root_norm=s["negative_root_norm"],
                          witness=info["witness"].get("witness_distance"), opening=info.get("opening"),
                          opening_checks=info["opening_checks"],
                          force_status=[f.get("status", "direct") for f in info["solves"]],
                          force_iterations=sum(f.get("iterations",0) for f in info["solves"])))
    x, h = initial_pair(model, cfg)
    x, h, preparation = advance_root(model, x, h, times[0], cfg)
    seed = matrix(x)
    exact_seed = model.reference_root(times[0]) if hasattr(model, "reference_root") else psd_root(model.reference(times[0]))
    for j, dt in enumerate(np.diff(times)):
        x, h, info = advance_root(model, x, h, dt, cfg)
        info["time"] = float(times[j+1])
        observe(x, info)
    return dict(model=name, method=method, n=n, chi=chi, steps=steps,
                seed_time=times[0], seed_error=float(np.linalg.norm(seed-exact_seed)), preparation=preparation,
                rtol=cfg.rtol, maxiter=cfg.maxiter, checkpoints=saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for name in ("fermion","s120"):
            for chi, steps in ((4,24),(16,24),(16,48)):
                for method in ("A","I","II"):
                    row = trajectory(name, method, chi, steps)
                    handle.write(json.dumps(row, allow_nan=False)+"\n")
                    handle.flush()


if __name__ == "__main__":
    main()
