"""Offline physical spin bank through fifteen sites."""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from ...interacting_scaling.probes.observe import digest, model
from .core import basis, reference

HERE = Path(__file__).resolve().parent
BANK = Path(os.environ.get("PREPARED_LARGE", "/private/tmp/prepared-dec21/large"))
TC = float(model.TC)


def name(n, v, t):
    return f"n{n}v{v:g}k{model.TIMES.index(t)}"


def record(n, v, t):
    path = HERE / "data" / (name(n, v, t) + ".json")
    return json.loads(path.read_text())


def probability(t):
    return 0.5 if t == TC else float(-np.expm1(-t))


def sample(n, v, t, done=0):
    job = record(n, v, t)
    row = job["states"][done]
    assert done >= 0 and done == row["done"]
    with np.load(BANK / name(n, v, t) / f"{done}.npz") as f:
        a = [f[f"arr_{j}"] for j in range(n)]
    assert digest(a) == row["hash"]
    return a, row["radius"]


@lru_cache(maxsize=2)
def density(n, v, t):
    import hashlib

    y = np.load(BANK / name(n, v, t) / "spin.npy")
    assert hashlib.sha256(y.tobytes()).hexdigest() == record(n, v, t)["spin_hash"]
    return y


def _complement(endpoint, done):
    # Complementary exposure immediately before the deterministic XX.
    # Each sample loads a fresh copy of the frozen endpoint.
    x, eps = endpoint
    for i in (2 * done, 2 * done + 2):
        x[i] = x[i][:, ::-1, :].copy()
    return x, eps


def target(n, v, t, done, partial=0.0):
    if partial == 0:
        return sample(n, v, t, done)
    if not 0 <= done < n // 2 or not 0 < partial <= 1:
        raise ValueError("invalid bath probability")
    p = probability(t)
    if partial == p:
        return sample(n, v, t, done + 1)
    if p > 0.5 and abs(partial - (1 - p)) < 1.0e-14:
        return _complement(sample(n, v, t, done + 1), done)
    q = [p] * done + [partial] + [0.0] * (n // 2 - 1 - done)
    rho = basis.bath(density(n, v, t), q)
    a, info = reference(rho, record(n, v, t)["density_rad"])
    return a, info["radius"]
