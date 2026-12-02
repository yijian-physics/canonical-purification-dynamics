"""Reproduce the finite-channel opening sweeps at a common physical time."""

import argparse
import json
from functools import partial
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import mpo, tn

from ..general_offcritical.spin import Adapter as Previous
from ..offcritical_siip.spin import local_channel
from ..offcritical_siip.spin_score import score
from ..pump_scaling.kernels import round_root
from .spin_open import _sweep, conditional_gram, power
from .spin_study import OUT


def alternative(n, marginal, w, f, cap, align, reflect):
    if not align and not reflect:
        return conditional_gram(n, marginal, w, f, cap)
    left = marginal(w - 1)
    local = power(marginal(w), 0.25, 1e-15)
    transition = np.kron(power(left, -0.25, 1e-15), np.eye(2)) @ local
    if align:
        u, _, vh = np.linalg.svd(local @ np.kron(power(left, 0.25, 1e-15), np.eye(2)))
        transition = transition @ (u @ vh)
    h = _sweep(n, w, f, local, transition)
    if reflect:
        reverse = tn.MPS(n, max_bond=f)
        reverse.tensors = [a.transpose(2, 1, 0) for a in h.tensors[::-1]]
        reverse.center = 0
        h = tn.compress(tn.add(h, reverse), f)[0]
    x, cut = round_root(mpo.multiply(h, mpo.adjoint(h)), cap)
    return x, {"negative_upper": cut}


def run(gram):
    rows = []
    for n in (8, 10):
        for gamma in (0.0, 1.0):
            base = Previous(n, gamma)
            for t in (0.01,) if gram else (0.001, 0.01):
                cap = 8 if gamma == 0 else 6
                marginal = partial(local_channel, h=t, gamma=gamma)
                if gram:
                    for w in (4, 5, 6, 7):
                        for f, c, strict in (
                            (2, 6, True),
                            (2, 8, True),
                            (3, 9, True),
                            (4, 16, True),
                            (6, 6, False),
                            (8, 8, False),
                        ):
                            tick = perf_counter()
                            x, _ = conditional_gram(n, marginal, w, f, c, strict=strict)
                            sec = perf_counter() - tick
                            rows.append(
                                {
                                    "n": n,
                                    "gamma": gamma,
                                    "t": t,
                                    "window": w,
                                    "factor": f,
                                    "cap": c,
                                    "strict": strict,
                                    "seconds": sec,
                                    "error": score(x, t, gamma)["upper"],
                                    "bond": x.bond_dimension(),
                                }
                            )
                else:
                    tick = perf_counter()
                    x, r = base.open(t, cap, 2 * cap)
                    sec = perf_counter() - tick
                    rows.append(
                        {
                            "n": n,
                            "gamma": gamma,
                            "t": t,
                            "cap": cap,
                            "mode": "original",
                            "width": 3,
                            "factor": cap,
                            "seconds": sec,
                            "error": score(x, t, gamma)["upper"],
                            "cut": r["negative_upper"],
                        }
                    )
                    for w, f, align, reflect in (
                        (3, cap, False, False),
                        (4, cap, False, False),
                        (5, cap, False, False),
                        (4, cap, True, False),
                        (4, cap, False, True),
                        (4, cap, True, True),
                        (5, 2 * cap, False, False),
                        (5, 2 * cap, True, True),
                    ):
                        tick = perf_counter()
                        x, r = alternative(n, marginal, w, f, cap, align, reflect)
                        sec = perf_counter() - tick
                        mode = (
                            "conditional"
                            + (" aligned" if align else "")
                            + (" reflected" if reflect else "")
                        )
                        rows.append(
                            {
                                "n": n,
                                "gamma": gamma,
                                "t": t,
                                "cap": cap,
                                "mode": mode,
                                "width": w,
                                "factor": f,
                                "seconds": sec,
                                "error": score(x, t, gamma)["upper"],
                                "cut": r["negative_upper"],
                            }
                        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gram", action="store_true")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    with (OUT / args.output).open("w") as out:
        json.dump(run(args.gram), out, indent=2, allow_nan=False)
        out.write("\n")
