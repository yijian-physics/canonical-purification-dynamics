"""Independent finite-time Monte Carlo witness of a global signed-root error lower bound."""

import argparse
import csv
import gzip
import json
from math import log, sqrt

import numpy as np

from ..root_only_certified.ring_native import fetch
from ..spcg_galerkin_scaling.ring_reference import references
from ..swssb import SCRAMBLE
from .ring_study import OUT, design, locate


def triple_kernel(alpha):
    absorb = np.array([((v >> 2) ^ ((v >> 1) & 1)) * 4 + (v & 1) for v in range(8)])
    kernel = alpha * SCRAMBLE.copy()
    kernel[absorb, np.arange(8)] += 1 - alpha
    return kernel


def sample_counts(n, alpha, t, samples, seed):
    """Independent exact-law continuous-time paths from the uniform odd sector."""
    rng = np.random.default_rng(seed)
    state = rng.integers(0, 2, (samples, n), dtype=np.int8)
    state[:, -1] = (state[:, :-1].sum(axis=1) + 1) % 2
    clocks = rng.poisson(n * t, samples)
    # One draw from the complete triple kernel for the selected site's event.
    cdf = triple_kernel(alpha).cumsum(axis=0).T
    cdf[:, -1] = 1
    for k in range(clocks.max(initial=0)):
        rows = np.flatnonzero(clocks > k)
        site = rng.integers(n, size=len(rows))
        left, right = (site - 1) % n, (site + 1) % n
        word = 4 * state[rows, left] + 2 * state[rows, site] + state[rows, right]
        dest = (rng.random((len(rows), 1)) >= cdf[word]).sum(axis=1)
        state[rows, left] = dest >> 2
        state[rows, site] = (dest >> 1) & 1
        state[rows, right] = dest & 1
    count = state.sum(axis=1)
    if np.any(count % 2 != 1):
        raise ArithmeticError("wrong sector in sampled path")
    return np.bincount(count, minlength=n + 1)


def tensor_counts(x):
    # Sum the nonnegative squared entries by Hamming weight without enumerating words.
    gram = np.ones((1, 1, 1))
    for a in x.a:
        nxt = np.zeros((len(gram) + 1, a.shape[-1], a.shape[-1]))
        for s in range(2):
            nxt[s : s + len(gram)] += a[:, s, :].T @ gram @ a[:, s, :]
        gram = nxt
    mass = gram[:, 0, 0]
    if np.min(mass) < -1e-13 or abs(mass.sum() - 1) > 1e-10:
        raise ArithmeticError("invalid numerical count masses")
    return np.maximum(mass, 0)


def witnessed(empirical, numerical, delta):
    """DKW simultaneous CDF interval, contracted to each two-outcome marginal."""
    r = sqrt(log(2 / delta) / (2 * sum(empirical)))
    f = np.cumsum(empirical) / sum(empirical)
    z = np.clip(np.cumsum(numerical), 0, 1)
    closest = np.clip(z, np.maximum(f - r, 0), np.minimum(f + r, 1))
    bound = np.hypot(
        np.sqrt(z) - np.sqrt(closest), np.sqrt(1 - z) - np.sqrt(1 - closest)
    )
    j = int(np.argmax(bound))
    return j, float(bound[j]), r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=32768)
    args = p.parse_args()
    if args.samples < 1:
        p.error("positive number of draws required")
    selections = [item for item in design() if item[0] == "fixed"]
    rows = []
    OUT.mkdir(exist_ok=True, parents=True)
    for item in selections:
        _, name, cfg, _ = item
        path = locate(item)
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        t = q["summary"]["reached"]
        with np.load(path.with_suffix("").with_suffix(".npz")) as f:
            x = fetch(f, "", cfg.n)
        seed = 6239479 + 10000 * cfg.n + round(100 * cfg.alpha)
        obs = sample_counts(cfg.n, cfg.alpha, t, args.samples, seed)
        num = tensor_counts(x)
        j, lower, radius = witnessed(obs, num, 1e-4 / len(selections))
        exact_cdf = None
        if cfg.n <= 16:
            ref = next(references(cfg.n, cfg.alpha, "uniform", [t]))
            count = np.array([bin(i).count("1") for i in range(len(ref))])
            exact_cdf = float(ref[count <= j].sum())
            if (
                not abs(obs[: j + 1].sum() / args.samples - exact_cdf) <= radius
                or lower > q["summary"]["endpoint"] + 1e-10
            ):
                raise ArithmeticError(("failed finite-chain validation", name))
        rows.append(
            {
                "case": name,
                "n": cfg.n,
                "alpha": cfg.alpha,
                "t": t,
                "cap": cfg.cap,
                "draws": args.samples,
                "seed": seed,
                "family_failure_probability": 1e-4,
                "cdf_radius": radius,
                "threshold": j,
                "empirical_cdf": obs[: j + 1].sum() / args.samples,
                "numerical_cdf": num[: j + 1].sum(),
                "exact_cdf": exact_cdf,
                "signed_lower_99_99_family": lower,
                "deterministic_translation_lower": q["summary"]["translation_lower"],
                "sampled_hist": json.dumps(obs.tolist()),
                "numerical_mass": json.dumps(num.tolist()),
            }
        )
    with (OUT / "ring_counts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            r["case"],
            r["signed_lower_99_99_family"],
            r["deterministic_translation_lower"],
        )


if __name__ == "__main__":
    main()
