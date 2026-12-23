"""Larger SWSSB runs. Sampled distances have additional population error."""

import argparse
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import kl_div, softmax

from ..swssb_unconditioned.lift import clock, step
from ..swssb_unconditioned.plain_mps import MPS
from ..swssb_unconditioned.sampler import _Law, advance_population, initial_population, score
from ..swssb_unconditioned.study import write
from .swssb import OUT


def sample(pop, a, radius, samples, seed, h=0.125):
    """One further channel at center zero. Estimate CMI and its decrease.

    Draw contexts b,e from a population train, sum over all eight support
    outcomes for P(s|b,e), and contract the train directly for P(s|b).
    Linear truncation and any negative-prefix repairs are systematic errors.
    """
    law = _Law(pop, True)
    n, d = pop.n, 2**radius
    w = 3 + 2*radius
    p = pop.to_population_marginal(-1-radius, w)
    p = p.reshape(d, 8, d).transpose(0, 2, 1).reshape(-1, 8)
    if p.min() <= 0:
        raise ArithmeticError("the full-support window marginal is unresolved")
    p /= p.sum(1, keepdims=True)
    kernel = clock(a, h)
    q = p @ kernel.T
    indices = list(range(-1-radius, -1)) + list(range(2, 2+radius))
    data = []
    rng = np.random.default_rng(seed)
    clips = dead = 0
    for start in range(0, samples, 2048):
        m = min(2048, samples-start)
        words = np.empty((m, n), dtype=bool)
        _, _, c, z = law.paths(words, rng)
        clips += c
        dead += z
        b = words[:, indices] @ (2**np.arange(2*radius-1, -1, -1))
        logs = np.empty((m, 8))
        for j in range(8):
            words[:, [-1, 0, 1]] = [(j >> k) & 1 for k in (2, 1, 0)]
            logs[:, j], _, c, z = law.paths(words)
            clips += c
            dead += z
        before = softmax(logs, axis=1)
        after = before @ kernel.T
        init = kl_div(before, p[b]).sum(axis=1)
        loss = init - kl_div(after, q[b]).sum(axis=1)
        data.append(np.column_stack((init, loss)))
    val = np.concatenate(data)
    avg, se = val.mean(axis=0), val.std(axis=0, ddof=1)/np.sqrt(samples)
    return dict(cmi=avg[0], cmi_se=se[0], loss=avg[1], loss_se=se[1],
                clipped=clips, zero_prefixes=dead, samples=samples, seed=seed)


def run(dest=OUT):
    rows, info = [], []
    dt, r = 0.25, 3
    for n, a in ((32, 0.8), (64, 0.8), (32, 0.95)):
        coarse, fine = [initial_population(n, "seeded", cap) for cap in (24, 32)]
        roots = {k:MPS(n, "seeded", 16) for k in ("plane", "polar")}
        start = MPS(n, "seeded", 16)
        cpu = dict(plane=0.0, polar=0.0)
        for k in range(5):
            if k:
                for c, state in ((4, coarse), (8, fine)):
                    for _ in range(c):
                        advance_population(state, a, dt/c)
                for method, root in roots.items():
                    t = process_time()
                    step(root, a, dt, r, r, method)
                    cpu[method] += process_time() - t
            trials = 32768 if k == 4 else 8192
            seed = 819100 + len(rows)*100
            ref = score(coarse, fine, trials, seed, x_is_population=True)
            for i, (method, root) in enumerate(roots.items()):
                entry = dict(n=n, alpha=a, width=9, dt=dt, cap=16, method=method,
                             t=k*dt, gates=root.gates, cpu_s=cpu[method],
                             gate_cut=root.gate_cut, seam_cut=root.seam_cut, seed=seed)
                for label, result in (
                        ("coarse", score(root, coarse, trials, seed+2*i+1)),
                        ("fine", score(root, fine, trials, seed+2*i+2)),
                        ("ref", ref), ("motion", score(start, fine, trials, seed+5))):
                    entry.update({label+"_"+key:v for key,v in result.items()})
                rows.append(entry)
                print(n, a, k*dt, method, *(entry[z] for z in (
                    "fine_estimate", "fine_clipped", "ref_estimate", "ref_clipped")),
                    flush=True)
            write("swssb_mps", rows, dest)
        for cap, pop, sub in ((24, coarse, 4), (32, fine, 8)):
            data = sample(pop, a, r, 8192, seed+cap)
            info.append(dict(n=n, alpha=a, width=9, t=1, dt=dt/sub, cap=cap, h=0.125, **data))
            print(info[-1], flush=True)
            write("swssb_probe", info, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
