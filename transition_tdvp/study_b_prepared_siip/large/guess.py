"""Uncertified physical estimates from local principal roots. No solver input hints."""

import json
import sys
from time import perf_counter as now
from time import process_time

import numpy as np

from ...interacting_scaling.probes.observe import initialize, rss
from ...rank_controlled_siip.reference.coupled import truncate
from ...rank_controlled_siip.reference.fit import Observer, overlap
from . import BANK, HERE, TC, _complement, digest, name
from .core import chain_distance, to_physical


def record(n, v, t):
    return json.loads((HERE / "predictions" / (name(n, v, t) + ".json")).read_text())


def sample(n, v, t, done=0):
    row = record(n, v, t)["states"][done]
    assert row["done"] == done and row["radius"] is None
    with np.load(BANK / name(n, v, t) / f"{done}.npz") as f:
        x = [f[f"arr_{i}"] for i in range(n)]
    assert digest(x) == row["hash"]
    return x, None


def target(n, v, t, done, partial=0.0):
    if partial == 0:
        return sample(n, v, t, done)
    p = record(n, v, t)["p"]
    if partial == p:
        return sample(n, v, t, done + 1)
    if p > 0.5 and abs(partial - (1 - p)) < 1.0e-14:
        return _complement(sample(n, v, t, done + 1), done)
    obs = Observer(t, V=v)
    x, _ = estimate(obs, n, done, partial)
    obs.clear()
    return x, None


def estimate(obs, n, k, partial=None, alt=False):
    pattern = obs.pattern(n // 2, k, partial)
    a = obs.prediction(pattern, 2 if alt else 3, 2, 2e-5 if alt else 2e-6)
    a, discard = truncate(a, 2.0e-7, ceiling=80)
    d = float(np.sqrt(overlap(a, a).real))
    a[0] = a[0] / d
    result, cost = to_physical(a)
    return result, dict(
        raw_norm=d,
        forecast_cut=float(discard),
        physical_cut=cost["physical_cut"],
        highest=max(q.shape[-1] for q in a),
    )


def build(sizes, kmax):
    obs = Observer(TC, V=0.5)
    for k in range(kmax + 1):
        for n in sizes:
            if k > n // 2:
                continue
            tic = now()
            cpu = process_time()
            key = name(n, 0.5, TC)
            file = HERE / "predictions" / (key + ".json")
            file.parent.mkdir(parents=True, exist_ok=True)
            out = BANK / key
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"{k}.npz"
            data = (
                record(n, 0.5, TC)
                if file.exists()
                else dict(n=n, t=TC, p=0.5, v=0.5, tier="convergence", states=[])
            )
            prior = data["states"]
            if k < len(prior) and path.exists():
                continue
            x, info = estimate(obs, n, k)
            elapsed = now() - tic
            h = digest(x)
            a = now()
            np.savez(path, *x)
            serial = now() - a
            a = now()
            with np.load(path) as f:
                assert digest([f[f"arr_{j}"] for j in range(n)]) == h
            load = now() - a
            check = now()
            y, secondary = estimate(obs, n, k, alt=True)
            delta = chain_distance(x, y)
            info.update(
                done=k,
                hash=h,
                bonds=[c.shape[-1] for c in x[:-1]],
                seconds=elapsed,
                alt=secondary,
                delta=delta,
                serialization=serial,
                load=load,
                radius=None,
                observer=now() - check,
                wall=now() - tic,
                cpu=process_time() - cpu,
                rss=rss(),
            )
            if k < len(prior):
                assert h == prior[k]["hash"]
            else:
                assert k == len(prior)
                prior.append(info)
                temp = file.with_suffix(".partial")
                temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
                temp.replace(file)
            print(key, k, max(info["bonds"]), delta, elapsed, info["wall"], rss(), flush=True)
    obs.clear()


if __name__ == "__main__":
    initialize()
    build([int(k) for k in sys.argv[2:]], int(sys.argv[1]))
