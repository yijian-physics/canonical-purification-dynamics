"""Regularized local marginal-root Procrustes on the periodic SWSSB population algebra."""

import argparse
import gzip
import json
from functools import lru_cache
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import expm

from cluster_dephasing import MPS
from .core import fit_unfolded
from ..root_only_certified.ring_tt import uniform
from ..spcg_galerkin_scaling.ring_reference import references
from ..swssb import ABSORB, SCRAMBLE

OUT = Path(__file__).with_name("results")
MARKS = (0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0)


@lru_cache(maxsize=128)
def event(alpha, h):
    """The exact finite channel of one site's Poisson clock."""
    return expm(
        h * ((1 - alpha) * np.kron(ABSORB, np.eye(2)) + alpha * SCRAMBLE - np.eye(8))
    )


def transform(x, op, offset, width, n):
    return np.einsum("uv,avr->aur", op, x.reshape(1 << offset, 1 << width, -1)).reshape(
        x.shape
    )


def unfold(x, offset, width, n):
    return (
        x.reshape(1 << offset, 1 << width, -1)
        .transpose(1, 0, 2)
        .reshape(1 << width, -1)
    )


def fit(initial, target, parity):
    """Original range and polar cutoffs on the diagonal doubled-site coordinates."""
    gate = np.eye(len(initial))
    masks = [np.arange(len(initial))]
    if parity:
        weight = np.array([bin(j).count("1") % 2 for j in range(len(initial))])
        masks = [np.flatnonzero(weight == q) for q in (0, 1)]
    for m in masks:
        a, b = initial[m], target[m]
        if not np.any(a) and not np.any(b):
            continue
        u = fit_unfolded(a, b)
        v = u.basis
        gate[np.ix_(m, m)] += v @ (u.rotation - np.eye(v.shape[1])) @ v.T
    return gate, float(np.linalg.norm(gate @ initial - target))


class RingState(MPS):
    """Only symbols |00> and |11> occur for these diagonal population updates."""

    def __init__(self, n, cap):
        x = uniform(n)
        self.tensors, self.n, self.max_bond = x.a, n, cap
        self.center = n - 1
        self.gate_cut = self.max_fit = 0.0
        self.gates = 0

    def block(self, left, width):
        self.move_center(left)
        block = self.tensors[left]
        for core in self.tensors[left + 1 : left + width]:
            block = block @ core.reshape(len(core), -1)
            block = block.reshape(block.shape[0], -1, core.shape[-1])
        return block

    def split(self, left, width, block):
        lost = 0.0
        for j in range(left, left + width - 1):
            d = len(block)
            u, s, v = np.linalg.svd(block.reshape(d * 2, -1), full_matrices=False)
            keep = max(1, min(self.max_bond, np.count_nonzero(s > 1e-13 * s[0])))
            lost += float(s[keep:] @ s[keep:])
            self.tensors[j] = u[:, :keep].reshape(d, 2, keep)
            block = s[:keep, None] * v[:keep]
        self.center = left + width - 1
        self.tensors[self.center] = block.reshape(len(block), 2, -1) / np.linalg.norm(
            block
        )
        return lost

    def marginal(self, start, width):
        if width == self.n:
            # Squaring the assembled real amplitude avoids cancellation at exact zeros.
            return cyclic_order(self.dense(), start, self.n) ** 2
        if start + width <= self.n:
            data = self.block(start, width)
            return np.einsum("asb,asb->s", data, data)
        front = start + width - self.n
        head = self.block(0, front)[0]
        env = head[:, :, None] * head[:, None, :]
        for core in self.tensors[front:start]:
            env = sum(core[:, k, :].T @ env @ core[:, k, :] for k in (0, 1))
        tail = self.tensors[start]
        for core in self.tensors[start + 1 :]:
            tail = (tail @ core.reshape(len(core), -1)).reshape(
                len(tail), -1, core.shape[-1]
            )
        tail = tail[:, :, 0]
        return np.maximum(
            0, np.einsum("at,fab,bt->tf", tail, env, tail, optimize=True).ravel()
        )

    def wrapped(self, gate, start, width):
        # Schmidt-decompose the cyclic gate in chain order. In the intervening
        # gap its virtual index is carried by an exact identity.
        sites = (start + np.arange(width)) % self.n
        order = np.argsort(sites)
        paired = gate.reshape((2,) * (2 * width)).transpose(
            np.column_stack((order, order + width)).ravel()
        )
        raw = paired.reshape(1, -1)
        pieces = {}
        for site in sites[order][:-1]:
            u, s, v = np.linalg.svd(raw.reshape(len(raw) * 4, -1), full_matrices=False)
            k = max(1, np.count_nonzero(s > 1e-14 * s[0]))
            pieces[site] = u[:, :k].reshape(len(raw), 2, 2, k)
            raw = s[:k, None] * v[:k]
        pieces[sites[order][-1]] = raw.reshape(len(raw), 2, 2, 1)
        rank = 1
        for j, core in enumerate(self.tensors):
            if j in pieces:
                g = pieces[j]
                transformed = np.einsum("aijb,ljr->lairb", g, core, optimize=True)
                rank = g.shape[-1]
            else:
                transformed = np.einsum("ab,lir->lairb", np.eye(rank), core)
            self.tensors[j] = transformed.reshape(-1, 2, core.shape[-1] * rank)
        self.center = self.n - 1
        self.move_center(0)
        lost = 0.0
        for j in range(self.n - 1):
            core = self.tensors[j]
            u, s, v = np.linalg.svd(
                core.reshape(len(core) * 2, -1), full_matrices=False
            )
            k = max(1, min(self.max_bond, np.count_nonzero(s > 1e-13 * s[0])))
            lost += float(s[k:] @ s[k:])
            self.tensors[j] = u[:, :k].reshape(len(core), 2, k)
            self.tensors[j + 1] = np.einsum(
                "ij,jkr->ikr", s[:k, None] * v[:k], self.tensors[j + 1]
            )
        self.center = self.n - 1
        self.tensors[-1] /= np.linalg.norm(self.tensors[-1])
        return lost

    def update(self, center, h, alpha, active, region, parity, physical=None):
        left_buffer = (region - active) // 2
        inside = (active - 3) // 2
        start = (center - 1 - inside - left_buffer) % self.n
        channel = event(alpha, h)
        if physical is None:
            p = self.marginal(start, region)
        else:
            p = (
                cyclic_order(physical, start, self.n)
                .reshape(1 << region, -1)
                .sum(axis=1)
            )
            at = (center - 1) % self.n
            local = cyclic_order(physical, at, self.n)
            local = transform(local, channel, 0, 3, self.n)
            physical[:] = cyclic_order(local, -at, self.n).reshape(physical.shape)
        noisy = transform(p, channel, left_buffer + inside, 3, region)
        a = unfold(
            np.sqrt(np.where(p > 2e-15 * p.max(), p, 0.0)), left_buffer, active, region
        )
        b = unfold(
            np.sqrt(np.where(noisy > 2e-15 * noisy.max(), noisy, 0.0)),
            left_buffer,
            active,
            region,
        )
        j = (start + left_buffer) % self.n
        if active == self.n and not parity:
            gate = fit_unfolded(a, b)
            self.max_fit = max(self.max_fit, gate.residual)
            v = cyclic_order(self.dense(), j, self.n)
            out = gate.act(v.reshape(1, -1, 1))
            out = cyclic_order(out, -j, self.n).reshape(1, -1, 1)
            self.gate_cut += self.split(0, active, out)
            self.gates += 1
            return
        gate, residual = fit(a, b, parity)
        self.max_fit = max(self.max_fit, residual)
        if j + active > self.n and self.n <= 12 and 2 * active >= self.n:
            # On small near-global validation windows the dense seam costs less
            # than the gate MPO. Compress in physical chain order in both cases.
            v = cyclic_order(self.dense(), j, self.n)
            out = cyclic_order(transform(v, gate, 0, active, self.n), -j, self.n)
            self.gate_cut += self.split(0, self.n, out.reshape(1, -1, 1))
        elif j + active <= self.n:
            data = self.block(j, active)
            out = np.einsum("uv,avb->aub", gate, data)
            self.gate_cut += self.split(j, active, out)
        else:
            self.gate_cut += self.wrapped(gate, j, active)
        self.gates += 1


def cyclic_order(vector, start, n):
    order = (start + np.arange(n)) % n
    return vector.reshape((2,) * n).transpose(order).reshape(-1)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def run(
    n,
    alpha,
    active=3,
    region=5,
    cap=20,
    dt=0.25,
    parity=False,
    horizon=8.0,
    output=OUT,
    physical_cache=False,
):
    if (
        not 3 <= active <= region <= n
        or cap < 1
        or not 0 <= alpha <= 1
        or not np.isfinite([dt, horizon]).all()
        or dt <= 0
        or horizon <= 0
    ):
        raise ValueError("invalid ring, fit dimensions or time controls")
    wall, cpu = perf_counter(), process_time()
    state = RingState(n, cap)
    if physical_cache and n > 20:
        raise ValueError("the dense physical-input control is limited to twenty sites")
    physical = state.dense() ** 2 if physical_cache else None
    times = [0.0]
    checkpoints = [t for t in MARKS if t < horizon] + [horizon]
    saved = [[a.copy() for a in state.tensors]]
    for end in checkpoints:
        while times[-1] < end:
            h = min(dt, end - times[-1])
            for center in range(n):
                state.update(center, h / 2, alpha, active, region, parity, physical)
            for center in reversed(range(n)):
                state.update(center, h / 2, alpha, active, region, parity, physical)
            next_time = end if h == end - times[-1] else times[-1] + h
            if next_time <= times[-1]:
                raise ArithmeticError("physical clock stopped advancing")
            times.append(next_time)
            saved.append([a.copy() for a in state.tensors])
    elapsed, cputime, peakrss = perf_counter() - wall, process_time() - cpu, rss()
    tick = perf_counter()
    if n >= 24:
        from ..compact_siip.ring_reference import references as batched

        observer = batched(n, alpha, times)
    else:
        observer = references(n, alpha, "uniform", times)
    rows = []
    for t, cores, p in zip(times, saved, observer):
        vec = cores[0][0]
        for a in cores[1:]:
            vec = (vec @ a.reshape(len(a), -1)).reshape(-1, a.shape[-1])
        vec = vec.ravel()
        err = float(np.linalg.norm(vec - np.sqrt(np.maximum(0, p))))
        rows.append(
            dict(
                t=t,
                signed=err,
                bond=max(a.shape[-1] for a in cores),
                even_weight=float(vec[p == 0] @ vec[p == 0]),
                negative_norm=float(np.linalg.norm(np.minimum(0, vec))),
            )
        )
    summary = dict(
        model="ring",
        n=n,
        alpha=alpha,
        active=active,
        region=region,
        cap=cap,
        dt=dt,
        parity=parity,
        physical_cache=physical_cache,
        horizon=horizon,
        reached=times[-1],
        peak=max(r["signed"] for r in rows),
        terminal=rows[-1]["signed"],
        steps=len(rows) - 1,
        gates=state.gates,
        max_fit=state.max_fit,
        gate_discarded_weight=state.gate_cut,
        evolution_s=elapsed,
        evolution_cpu_s=cputime,
        observer_s=perf_counter() - tick,
        evolution_rss_mib=peakrss,
        process_rss_mib=rss(),
        peak_bond=max(r["bond"] for r in rows),
    )
    output.mkdir(exist_ok=True, parents=True)
    where = (
        output
        / f"ring_n{n}_a{alpha:g}_w{active}_r{region}_c{cap}_dt{dt:g}_{'parity' if parity else 'native'}{'_cache' if physical_cache else ''}_t{horizon:g}.json.gz"
    )
    with gzip.open(where, "wt") as f:
        json.dump(dict(summary=summary, scores=rows), f, allow_nan=False)
    print(json.dumps(summary), flush=True)
    return summary, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--alpha", type=float, default=0.44)
    p.add_argument("--active", type=int, default=3)
    p.add_argument("--region", type=int, default=5)
    p.add_argument("--cap", type=int, default=20)
    p.add_argument("--dt", type=float, default=0.25)
    p.add_argument("--parity", action="store_true")
    p.add_argument("--physical-cache", action="store_true")
    p.add_argument("--horizon", type=float, default=8.0)
    p.add_argument("--output", type=Path, default=OUT)
    run(**vars(p.parse_args()))
