"""Independent linear population-TT reference and signed global overlap sampling.

Only the offline observer evolves a population. It applies finite stochastic
matrices to the TT, without rotations, conditional fits, or square-root updates.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from .lift import event
from .scaling_observer import MARKS, OUT
from .tensor import ConditionalRing, _geometry


def advance_population(state, alpha, step):
    gate = event(alpha, step / 2)
    for j in (*range(state.n), *reversed(range(state.n))):
        if state.layout == "moving":
            state._relocate((j - 1) % state.n, 3)
        lo, hi, perm, inv = _geometry(state.order, (j - 1) % state.n, 3)
        block = state._block(lo, hi)
        dl, _, dr = block.shape
        dims = (dl,) + (2,) * (hi - lo) + (dr,)
        data = block.reshape(dims).transpose(perm).reshape(dl, 8, -1)
        data = gate @ data
        state._split(
            lo,
            hi,
            data.reshape(tuple(dims[a] for a in perm))
            .transpose(inv)
            .reshape(block.shape),
        )


class Distribution:
    """Sequential Born sampling or sampling the positive part of TT conditionals."""

    def __init__(self, tensors, born):
        self.born = born
        cores = [a.copy() for a in tensors]
        n = len(cores)
        if born:
            for j in range(n - 1, 0, -1):
                left, _, right = cores[j].shape
                u, r = np.linalg.qr(cores[j].reshape(left, 2 * right).T)
                cores[j] = u.T.reshape(-1, 2, right)
                cores[j - 1] = cores[j - 1] @ r.T
        self.cores = cores
        self.suffix = [None] * (n + 1)
        self.suffix[n] = np.ones(1)
        if not born:
            for j in reversed(range(n)):
                v = cores[j].sum(axis=1) @ self.suffix[j + 1]
                self.suffix[j] = v / np.linalg.norm(v)

    def paths(self, rng, samples, words=None):
        generate = words is None
        if generate:
            words = np.zeros((samples, len(self.cores)), np.uint8)
        env = np.ones((samples, 1))
        logp = np.zeros(samples)
        clipped = empty = 0
        for j, a in enumerate(self.cores):
            z = env @ a[:, 0, :]
            o = env @ a[:, 1, :]
            if self.born:
                pz = np.einsum("br,br->b", z, z)
                po = np.einsum("br,br->b", o, o)
            else:
                pz = z @ self.suffix[j + 1]
                po = o @ self.suffix[j + 1]
                # Relative threshold only labels material positivity repairs.
                clipped += np.count_nonzero(
                    np.minimum(pz, po) < -1e-12 * np.maximum(abs(pz), abs(po))
                )
                pz, po = np.maximum(pz, 0), np.maximum(po, 0)
            den = pz + po
            empty += np.count_nonzero(den == 0)
            p1 = np.divide(po, den, out=np.full(samples, 0.5), where=den > 0)
            if generate:
                words[:, j] = rng.random(samples) < p1
            bit = words[:, j].astype(bool)
            prob = np.where(
                bit, p1, np.divide(pz, den, out=np.full(samples, 0.5), where=den > 0)
            )
            with np.errstate(divide="ignore"):
                logp += np.log(prob)
            env = np.where(bit[:, None], o, z)
            norm = np.linalg.norm(env, axis=1)
            env /= np.where(norm > 0, norm, 1)[:, None]
        return words, logp, np.sign(env[:, 0]), clipped, empty


def estimate(
    x,
    p,
    per_source=8192,
    seed=60511,
    batch=1024,
    order_x=None,
    order_p=None,
    x_is_population=False,
):
    """Unbiased mixture estimator for the two normalized sequential laws.

    The two samples are stratified. A negative signed amplitude costs more
    than its absolute value. Report empirical standard error and all repairs.
    """
    if per_source < 2 or batch < 1:
        raise ValueError(
            "at least two samples per source and a positive batch are required"
        )
    rng = np.random.default_rng(seed)
    dx, dp = Distribution(x, not x_is_population), Distribution(p, False)
    strata = []
    clip = dead = 0
    for source in (dx, dp):
        values = []
        for offset in range(0, per_source, batch):
            m = min(batch, per_source - offset)
            w, src, sign, c, d = source.paths(rng, m)
            if order_x is not None:
                src_order = order_p if source is dp else order_x
                dest_order = order_x if source is dp else order_p
                w = w[:, np.argsort(src_order)[dest_order]]
            if source is dp:
                _, lx, sign, _, _ = dx.paths(rng, m, w)
                lp = src
            else:
                _, lp, _, c, d = dp.paths(rng, m, w)
                lx = src
            clip += c
            dead += d
            if x_is_population:
                sign = np.ones(m)
            u = abs((lx - lp) / 2)
            e = np.exp(-u)
            sech = 2 * e / (1 + e * e)
            local = np.where(sign < 0, 2 * (1 + sech), 2 * np.tanh(u) ** 2 / (1 + sech))
            values.extend(local)
        strata.append(np.asarray(values))
    est = sum(x.mean() for x in strata) / 2
    se = np.sqrt(sum(x.var(ddof=1) for x in strata) / per_source) / 2
    return dict(
        estimate=float(np.sqrt(est)),
        squared_estimate=float(est),
        squared_se=float(se),
        two_se_lower=float(np.sqrt(max(0, est - 2 * se))),
        two_se_upper=float(np.sqrt(est + 2 * se)),
        samples=2 * per_source,
        material_clipped_conditionals=clip,
        zero_prefixes=dead,
    )


def run(
    n,
    alpha,
    prep,
    cap,
    dt,
    horizon,
    folder,
    samples,
    save_populations=None,
    layout="folded",
    grid_step=None,
):
    if dt <= 0 or horizon <= 0 or not np.isfinite([dt, horizon]).all():
        raise ValueError("positive finite time controls required")
    ref = ConditionalRing(n, cap, prep, layout=layout)
    t = 0.0
    rows = []
    start = perf_counter()
    files = {}
    for path in folder.glob("t*.npz"):
        clock = float(path.stem[1:])
        if clock in files:
            raise ValueError(f"two snapshot filenames encode the same time ({clock})")
        if 0 <= clock <= horizon:
            files[clock] = path
    clocks = {v for v in MARKS if 0 <= v < horizon} | {horizon} | files.keys()
    if grid_step is not None:
        from .study import clocks as integration_clocks

        clocks.update(integration_clocks(horizon, grid_step))
    for end in sorted(clocks):
        while t < end:
            h = min(dt, end - t)
            advance_population(ref, alpha, h)
            t = end if h == end - t else t + h
        file = files.get(end)
        if save_populations is not None:
            save_populations.mkdir(parents=True, exist_ok=True)
            name = file.name if file is not None else f"t{end:g}.npz"
            np.savez(save_populations / name, *ref.tensors, order=ref.order)
        if file is None:
            continue
        with np.load(file) as d:
            x = [d[f"arr_{i}"] for i in range(n)]
            order = (
                d["order"].astype(int) if "order" in d.files else np.array(ref.order)
            )
        row = dict(
            t=t,
            **estimate(
                x, ref.tensors, samples, order_x=order, order_p=np.array(ref.order)
            ),
        )
        rows.append(row)
        print(t, row["estimate"], row["two_se_upper"], flush=True)
    res = dict(
        n=n,
        alpha=alpha,
        prep=prep,
        cap=cap,
        dt=dt,
        time=horizon,
        layout=layout,
        grid_step=grid_step,
        seconds=perf_counter() - start,
        profile=folder.name,
        samples_per_source=samples,
        population_cache=save_populations.name
        if save_populations is not None
        else None,
        rows=rows,
    )
    dest = (
        OUT
        / f"scaling_reference_{folder.name}_c{cap}_h{dt:g}_t{horizon:g}{'_moving' if layout == 'moving' else ''}{'_grid' + format(grid_step, 'g') if grid_step is not None else ''}.json"
    )
    dest.write_text(json.dumps(res, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("alpha", type=float)
    p.add_argument("prep")
    p.add_argument("cap", type=int)
    p.add_argument("dt", type=float)
    p.add_argument("time", type=float)
    p.add_argument("snapshots", type=Path)
    p.add_argument("--samples", type=int, default=8192)
    p.add_argument("--save-populations", type=Path)
    p.add_argument("--layout", choices=["folded", "moving"], default="folded")
    p.add_argument(
        "--grid-step",
        type=float,
        help="also save every endpoint of the given physical sweep size",
    )
    args = p.parse_args()
    run(
        args.n,
        args.alpha,
        args.prep,
        args.cap,
        args.dt,
        args.time,
        args.snapshots,
        args.samples,
        args.save_populations,
        args.layout,
        args.grid_step,
    )
