"""Negative Born weight as a reference-independent lower bound on root error."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from .scaling_observer import OUT
from .scaling_reference import Distribution


def profile(folder, samples, seed=746097, times=None):
    rng = np.random.default_rng(seed)
    rows = []
    for file in sorted(folder.glob("t*.npz"), key=lambda p: float(p.stem[1:])):
        if times is not None and float(file.stem[1:]) not in times:
            continue
        with np.load(file) as d:
            keys = sorted(
                (k for k in d.files if k.startswith("arr_")), key=lambda k: int(k[4:])
            )
            src = Distribution([d[k] for k in keys], True)
        negative = 0
        for i in range(0, samples, 1024):
            _, _, sign, _, _ = src.paths(rng, min(1024, samples - i))
            negative += np.count_nonzero(sign < 0)
        lo = (
            float(beta.ppf(1e-9, negative, samples - negative + 1)) if negative else 0.0
        )
        rows.append(
            dict(
                t=float(file.stem[1:]),
                negative=negative,
                negative_norm=float(np.sqrt(negative / samples)),
                signed_lcb=float(np.sqrt(lo)),
                negative_norm_upper_95=float(
                    np.sqrt(beta.isf(0.05, negative + 1, samples - negative))
                )
                if negative < samples
                else 1.0,
                negative_norm_upper_at_point_risk=float(
                    np.sqrt(beta.isf(1e-9, negative + 1, samples - negative))
                )
                if negative < samples
                else 1.0,
            )
        )
    if not rows:
        raise ValueError("no saved time points")
    if times is not None and set(times) != {r["t"] for r in rows}:
        raise ValueError("missing requested sign-check clock")
    suffix = "" if times is None else "_t" + "-".join(format(t, "g") for t in times)
    out = OUT / f"scaling_sign_{folder.name}{suffix}.json"
    out.write_text(
        json.dumps(
            dict(
                profile=folder.name,
                samples=samples,
                seed=seed,
                times=times,
                point_risk=1e-9,
                peak=max(r["signed_lcb"] for r in rows),
                rows=rows,
            ),
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    print(out.name, rows[-1], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--samples", type=int, default=32768)
    p.add_argument("--times", nargs="+", type=float)
    args = p.parse_args()
    profile(args.folder, args.samples, times=args.times)
