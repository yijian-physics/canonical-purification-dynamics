"""Score a saved signed-root TT against an offline population TT at common clocks."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .scaling_reference import estimate
from .scaling_observer import OUT


def unpack(path):
    with np.load(path) as data:
        order = data["order"].astype(int)
        return [data[f"arr_{j}"] for j in range(len(order))], order


def score(
    root, target, samples, population=False, times=None, seed=60511, holdout=None
):
    rows = []
    targets = {float(f.stem[1:]): f for f in target.glob("t*.npz")}
    for f in sorted(root.glob("t*.npz"), key=lambda f: float(f.stem[1:])):
        t = float(f.stem[1:])
        if t not in targets or times is not None and t not in times:
            continue
        x, ox = unpack(f)
        p, op = unpack(targets[t])
        stats = estimate(
            x, p, samples, seed=seed, order_x=ox, order_p=op, x_is_population=population
        )
        rows.append(dict(t=float(f.stem[1:]), **stats))
    if not rows:
        raise ValueError(f"no shared snapshots in {root} and {target}")
    if times is not None and set(times) != {r["t"] for r in rows}:
        raise ValueError("missing requested signed-score clock")
    data = dict(
        times=times,
        seed=seed,
        root_profile=root.name,
        reference=target.name,
        samples_per_law=samples,
        first_is_population=population,
        reached=rows[-1]["t"],
        peak=max(r["estimate"] for r in rows),
        rows=rows,
    )
    suffix = "" if times is None else "_t" + "-".join(format(t, "g") for t in times)
    dest = OUT / f"scaling_score_{root.name}_{target.name}{suffix}.json"
    peak = data["peak"]
    if holdout is not None:
        if not times or population or Path(holdout).name != holdout:
            raise ValueError(
                "a named holdout requires explicit clocks and a signed root"
            )
        data = dict(root=root.name, reference=target.name, seed=seed)
        data.update(rows[0] if len(rows) == 1 else {"rows": rows})
        dest = OUT / holdout
    dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(dest.name, rows[-1]["t"], peak, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--populations", action="store_true")
    parser.add_argument("--times", nargs="+", type=float)
    parser.add_argument("--seed", type=int, default=60511)
    parser.add_argument(
        "--holdout",
        help="save a separately seeded signed-score journal with this filename",
    )
    args = parser.parse_args()
    score(
        args.root,
        args.target,
        args.samples,
        args.populations,
        args.times,
        args.seed,
        args.holdout,
    )
