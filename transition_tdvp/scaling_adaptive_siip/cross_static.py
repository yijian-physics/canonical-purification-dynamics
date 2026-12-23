"""Offline N=9 static ranks and physical root velocities. No solver imports these data."""

from pathlib import Path
import numpy as np
from ..adaptive_spatial_siip.crossing import save
from ..adaptive_spatial_siip.diagnostic import paired
from ..dynamical_markov.model import TIMES
from ..dynamical_markov.reference import rho, root, physical_generator

OUT = Path(__file__).with_name("cross_static")
CAPS = (16, 24, 32, 40, 48, 64, 80)


def normalized_tt_error(a, cap):
    """Normalized signed error of left-to-right TT-SVD.

    The discarded pieces live in orthogonal complements, so <x,x_tr>
    equals ||x_tr||². Use that identity to avoid exporting a dense chain
    of Kronecker products. The input must have unit norm.
    """
    assert abs(np.linalg.norm(a) - 1) < 1e-11
    q = 1
    z = a
    loss = 0.0
    for _ in range(a.ndim - 1):
        _, s, v = np.linalg.svd(z.reshape(q * 4, -1), full_matrices=False)
        q = min(len(s), cap)
        loss += s[q:] @ s[q:]
        z = s[:q, None] * v[:q]
    return np.sqrt(2 * loss / (1 + np.linalg.norm(z)))


def derivative(n, t):
    """Physical density derivative and unshifted Sylvester inverse on support."""
    a = rho(n, 0.5, t)
    ind, g = physical_generator(n, 0.5)
    ix = np.ix_(ind, ind)
    d = (g @ a[ix].ravel()).reshape(len(ind), len(ind))
    z = root(a)
    e, Q = np.linalg.eigh(z[ix])
    s = e[:, None] + e[None, :]
    b = Q.conj().T @ d @ Q
    result = np.zeros_like(a)
    result[ix] = Q @ np.divide(b, s, out=np.zeros_like(b), where=s > 1e-10) @ Q.conj().T
    residual = np.linalg.norm(z[ix] @ result[ix] + result[ix] @ z[ix] - d) / np.linalg.norm(d)
    return paired(z, n), paired(result, n), residual


def inspect(n, t):
    y, v, res = derivative(n, t)
    norm = np.linalg.norm(v)
    v /= norm
    tails = []
    for cut in range(1, n):
        z = y.reshape(4**cut, -1)
        p, s, h = np.linalg.svd(z, full_matrices=False)
        w = v.reshape(z.shape)
        d = np.linalg.svd(w, compute_uv=False)
        for cap in CAPS:
            away = w - p[:, :cap] @ (p[:, :cap].conj().T @ w)
            away -= (away @ h[:cap].conj().T) @ h[:cap]
            tails.append(
                dict(
                    n=n,
                    t=t,
                    cut=cut,
                    cap=cap,
                    state=np.linalg.norm(s[cap:]),
                    velocity=np.linalg.norm(d[cap:]),
                    outside=np.linalg.norm(away),
                )
            )
    summaries = []
    for cap in CAPS:
        group = [r for r in tails if r["cap"] == cap]
        summaries.append(
            dict(
                n=n,
                t=t,
                cap=cap,
                derivative_norm=norm,
                relative_residual=res,
                state_lower=max(r["state"] for r in group),
                velocity_lower=max(r["velocity"] for r in group),
                outside=max(r["outside"] for r in group),
                state_tt=normalized_tt_error(y, cap),
                velocity_tt=normalized_tt_error(v, cap),
            )
        )
    return summaries, tails


def main():
    reports = []
    rows = []
    for t in TIMES:
        s, r = inspect(9, t)
        print(next(v for v in s if v["cap"] == 40), flush=True)
        reports.extend(s)
        rows.extend(r)
    save(OUT / "ranks.csv", reports)
    save(OUT / "cuts.csv.gz", rows)


if __name__ == "__main__":
    main()
