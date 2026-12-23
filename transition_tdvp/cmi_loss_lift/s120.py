"""S120 channel diagnostics and signed root trajectories on unrestricted spins."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from time import process_time

import numpy as np

from factor_tdvp.tangent_solver import matrix, tn
from ..local_lift_comparison import core, spin

OUT = Path(__file__).with_name("results")


def _flip(p, n, sites):
    """Conjugate by a product of Z flips in the common X eigenbasis."""
    axes = tuple(sites) + tuple(n + j for j in sites)
    return np.flip(p.reshape((2,) * (2 * n)), axes).reshape(p.shape)


@lru_cache(maxsize=12)
def initial(n, prep):
    """Ordinary physical density, averaging all preparations with no register."""
    if prep == "polarized":
        return np.full((1 << n, 1 << n), 2.0**(-n))
    if n % 2 or prep not in ("fair", "biased"):
        raise ValueError("expected even-length Bell-dimer chain")
    dimer = np.array([1.0, 0, 0, 1])
    p = np.ones((1, 1))
    for _ in range(n // 2):
        p = np.kron(p, (0.25 * np.outer(dimer, dimer) + 0.75 * np.diag(dimer)) / 2)
    a = 0.25 if prep == "biased" else 0.5
    p = (1 - a) * p + a * _flip(p, n, [1])
    for j in range(1, n - 2, 2):
        p = (p + _flip(p, n, [j, j + 2])) / 2
    return p


def reduced(rho, n, keep):
    keep = list(keep)
    traced = sorted(set(range(n)) - set(keep))
    perm = keep + traced
    v = rho.reshape((2,) * (2 * n)).transpose(perm + [n + j for j in perm])
    dk, dt = 2**len(keep), 2**len(traced)
    return np.einsum("aibi->ab", v.reshape(dk, dt, dk, dt))


def root_entropy(rho):
    """Real symmetric root and entropy, with the fit driver's relative cutoff."""
    if np.all(rho == 1.0 / len(rho)):
        return rho.copy(), 0.0
    vals, vecs = np.linalg.eigh(rho)
    if vals.min() < -1e-12 or abs(vals.sum() - 1) > 2e-11:
        raise ArithmeticError("invalid density matrix")
    vals = np.where(vals > 2e-15 * vals[-1], vals, 0.0)
    pos = vals[vals > 0]
    return (vecs * np.sqrt(vals)) @ vecs.T, -pos @ np.log(pos)


def entropy(rho):
    vals = np.linalg.eigvalsh(rho)
    vals = vals[vals > 0]
    return -vals @ np.log(vals)


def marginal(n, prep, jumps, elapsed, start, width):
    """Schur update on a local initial marginal. No evolved reference enters."""
    if prep == "polarized":
        rho = initial(width, prep)
    elif width == n:
        rho = initial(n, prep)
    elif start % 2 == width % 2 == 0:
        # Proper complete-dimer intervals agree with the fair preparation.
        rho = initial(width, "fair")
    else:
        raise ValueError("expected complete dimers")
    return rho * spin.scheduled_marginal(start, width, jumps, elapsed) * (1 << width)


def unfold(x, n, start, width):
    site_pairs = tn.to_interleaved(x, n).reshape(4**start, 4**width, -1)
    return site_pairs.transpose(1, 0, 2).reshape(4**width, -1)


def optimum(a, b):
    """Exact-input Procrustes, restricted to the active rows with the whole exterior."""
    if a.shape[0] > 2 * a.shape[1]:
        a, b = np.hsplit(np.linalg.qr(np.hstack([a, b]), mode="r"), 2)
    u, _, vh = np.linalg.svd(b @ a.T, full_matrices=False)
    return np.linalg.norm((u @ vh) @ a - b)


def windows(n, prep, term, w, r):
    j, support, _ = term
    if prep == "polarized":
        return core.geometry(n, j, support, w, r)

    # Enclose complete dimers. For a tie place the extra dimer on the left.
    def left(width):
        return min(n - width, max(0, 2 * ((2 * j + support - width + 1) // 4)))

    if w % 2 or r % 2 or not 4 <= w <= r <= n:
        raise ValueError("invalid dimer widths")
    return left(w), w, left(r), r


def fit_gate(p, left, w, m, r, term, h, method):
    channel = spin.channel(h, term, r)
    q = channel(p, m)
    if method == "polar":
        if r != w:
            raise ValueError("Schur polar needs matching windows")
        return _SchurPolar(p, q, channel(np.ones_like(p), m), w)
    if method != "procrustes":
        raise ValueError("unknown method")
    return core.fit(p, q, left - m, w)


def one(n, prep, t, h, term, settings, prefix=False):
    """Single-clock experiments at a physical time or a bonds-first prefix."""
    jumps = spin.terms(n, 0.0)
    times = np.full(len(jumps), t, dtype=float)
    if prefix:
        times[:jumps.index(term)] += h
    full = marginal(n, prep, jumps, times, 0, n)
    post = spin.channel(h, term, n)(full, 0)
    x, hx = root_entropy(full)
    y, hy = root_entropy(post)
    j, size, _ = term
    rest = sorted(set(range(n)) - set(range(j, j + size)))
    hrest = entropy(reduced(full, n, rest))
    records = []
    for w, r, method in settings:
        left, _, m, _ = windows(n, prep, term, w, r)
        window = list(range(left, left + w))
        buf = [k for k in window if k in rest]
        common = hrest - entropy(reduced(full, n, buf))
        pre = entropy(reduced(full, n, window)) + common - hx
        after = entropy(reduced(post, n, window)) + common - hy
        a, b = unfold(x, n, left, w), unfold(y, n, left, w)
        p = marginal(n, prep, jumps, times, m, r)
        gate = fit_gate(p, left, w, m, r, term, h, method)
        trial = gate.act(a[None])[0]
        records.append(
            dict(
                n=n, prep=prep, method=method, t=t, h=h,
                bonds_first_prefix=int(prefix), site=j, support=size,
                width=w, fit=r, left=left, fit_left=m,
                cmi=pre, cmi_post=after, loss=pre - after,
                motion=np.linalg.norm(a - b), best=optimum(a, b),
                fit_residual=gate.residual, local=np.linalg.norm(trial - b),
            )
        )
    return records


def evolution(n, prep, w, r, cap=16, step=0.125, count=8, method="polar"):
    """Connected compressed signed root. The exact reference only scores endpoints."""
    jumps = spin.terms(n, 0.0)
    elapsed = np.zeros(len(jumps))
    x0 = root_entropy(initial(n, prep))[0]
    state = tn.from_dense(tn.to_interleaved(x0, n), n, cap)
    history = []
    cpu = 0.0
    for k in range(count + 1):
        start = process_time()
        if k:
            for i, term in enumerate(jumps):
                left, _, m, _ = windows(n, prep, term, w, r)
                p = marginal(n, prep, jumps, elapsed, m, r)
                gate = fit_gate(p, left, w, m, r, term, step, method)
                core.apply(state, left, w, gate, cap)
                elapsed[i] += step
        cpu += process_time() - start
        ref = root_entropy(marginal(n, prep, jumps, elapsed, 0, n))[0] if k else x0
        history.append(
            dict(
                n=n, prep=prep, method=method, width=w, fit=r, cap=cap, dt=step,
                t=k * step, gates=k * len(jumps), error=np.linalg.norm(matrix(state) - ref),
                motion=np.linalg.norm(ref - x0), bond=state.bond_dimension(), cpu_s=cpu,
            )
        )
    return history


class _SchurPolar:
    """Polar of Z -> Phi(Z sqrt(p)) q^(-1/2), by physical row.

    Used for full-rank dimer marginals. Pairing the physical and ancilla indices
    into each spatial MPS site is undone and restored inside act().
    """

    def __init__(self, p, q, channel, width):
        if p.shape[0] != 2**width:
            raise ValueError("density and window width disagree")
        self.width = width
        x = root_entropy(p)[0]
        y = root_entropy(q)[0]
        if np.linalg.eigvalsh(y)[0] <= 1e-11:
            raise ValueError("Schur polar requires a full rank local output")
        inv_y = np.linalg.inv(y)
        self.rotation = []
        for i in range(2**width):
            T = inv_y @ (channel[i, :, None] * x.T)
            u, _, vt = np.linalg.svd(T, full_matrices=False)
            self.rotation.append(u @ vt)
        self.rotation = np.asarray(self.rotation)
        local = tn.to_interleaved(x, width).reshape(1, -1, 1)
        self.residual = np.linalg.norm(
            self.act(local).ravel() - tn.to_interleaved(y, width)
        )

    def act(self, block):
        d, m, r = block.shape
        w = self.width
        perm = list(range(1, 2 * w, 2)) + list(range(2, 2 * w + 1, 2)) + [0, 2 * w + 1]
        data = block.reshape(d, *([2] * (2 * w)), r).transpose(perm)
        out = self.rotation @ data.reshape(2**w, 2**w, d * r)
        return out.reshape(data.shape).transpose(np.argsort(perm)).reshape(d, m, r)


def channel_sweep():
    step = 0.125
    regular = [(4, 6, "procrustes"), (6, 7, "procrustes")]
    dimer = [(4, 4, "polar"), (6, 6, "polar"), (4, 6, "procrustes")]
    for prep in ["polarized", "fair", "biased"]:
        for k in range(8):
            for term in spin.terms(8, 0.0):
                settings = regular if prep == "polarized" else dimer
                yield from one(8, prep, k * step, step, term, settings, prefix=True)
    for n in [8, 10]:
        for t in [0.001, 0.01, 0.125, 0.5]:
            for term in [(0, 1, 1.0), (0, 2, 1.0), (n // 2 - 1, 2, 1.0)]:
                settings = [
                    (2, 4, "procrustes"),
                    (4, 6, "procrustes"),
                    (6, min(n - 1, 8), "procrustes"),
                ]
                yield from one(n, "polarized", t, step, term, settings)


def trajectory_sweep():
    for n in [8, 10]:
        for prep in ["polarized", "fair", "biased"]:
            yield from evolution(n, prep, 4, 6, method="procrustes")
            if prep == "polarized":
                yield from evolution(n, prep, 6, min(n - 1, 8), method="procrustes")
            else:
                yield from evolution(n, prep, 4, 4)
                yield from evolution(n, prep, 6, 6)
    yield from evolution(10, "biased", 6, 6, cap=32)
    yield from evolution(10, "biased", 6, 6, step=0.0625, count=16)


def save(rows, path):
    with path.open("w", newline="") as stream:
        first = next(rows)
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    save(channel_sweep(), args.out / "s120_channels.csv")
    save(trajectory_sweep(), args.out / "s120_trajectories.csv")


if __name__ == "__main__":
    main()
