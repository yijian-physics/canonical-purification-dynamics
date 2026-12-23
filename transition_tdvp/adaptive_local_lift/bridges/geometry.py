"""Reference-only one-gate geometry. No parity information enters a numerical update."""

import argparse
from pathlib import Path
from time import perf_counter
import threading

import numpy as np

from ...adaptive_spatial_siip.crossing import save, rss
from ...dynamical_markov import bridge as legacy
from ...dynamical_markov.model import TC, TIMES
from ...dynamical_markov.reference import rho, root
from ...local_lift_comparison import core
from ...scaling_adaptive_siip.cross import watchdog

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
KEY = (0.001, TC)


def sectors(a, k, indices):
    """SVD left vectors grouped by paired physical and reference parity."""
    i = np.arange(len(a))
    sector = np.zeros_like(i)
    for j in range(k):
        sector ^= (i >> (2 * j)) & 3
    assert np.all(sector[indices] == (sector ^ 3))
    # A state supported on even row and column parity has disjoint exterior columns.
    result = {}
    columns = np.zeros(a.shape[1], dtype=int)
    for s in range(4):
        block = a[sector == s]
        columns += np.any(block != 0, axis=0)
        u, d, _ = np.linalg.svd(block, full_matrices=False)
        r = int((d > 1e-13).sum())
        result[s] = (i[sector == s], u[:, :r], d[:r] ** 2)
    if np.any(columns > 1):
        raise ValueError("observer requires orthogonal parity sectors")
    out = []
    for s in range(4):
        rows, u, p = result[s]
        cols, v, q = result[s ^ 3]
        order = np.searchsorted(cols, indices[rows])
        out.append((p, q, u.conj().T @ v[order]))
    return out


def optimum(y, n, k, right_width=None):
    """Evaluate ||Z X†||_1 via small Gram factors for simultaneous parity pairs."""
    m = k if right_width is None else right_width
    if k == m == 2:
        return legacy.optimum(y, n, k, check=True)
    a, b = legacy.unfold(y, n, k)[0], legacy.unfold(y, n, m)[1]
    left, right = sectors(a, k, legacy.flip(k)[0]), sectors(b, m, legacy.flip(m)[1])
    c, s = legacy.WEIGHTS
    value = 0.0
    for p, q, u in left[:2]:
        for r, t, v in right:
            diag = np.r_[np.kron(p, r), np.kron(q, t)]
            cut = len(p) * len(r)
            if cut == 0 or cut == len(diag):
                value += diag.sum()
                continue
            g = np.eye(len(diag), dtype=complex)
            g[:cut, cut:] = 2 * c * s * np.kron(u, v)
            g[cut:, :cut] = g[:cut, cut:].conj().T
            z = np.linalg.cholesky(g).conj().T * diag
            value += np.linalg.svd(z, compute_uv=False).sum()
    return np.sqrt(max(0.0, 2 - 2 * value))


def active_action(y, n, k, gate, right_width=None):
    """Evaluate the action on the exact joined input without materializing it.

    For M=XX†, target Z=(c+sD)X and U=1+B(R−1)B†,
    tr[Z†UX] = tr[(c+sD)M] + tr[(R−1) B† M (c+sD)B].
    """
    m = k if right_width is None else right_width
    a, b = legacy.unfold(y, n, k)[0], legacy.unfold(y, n, m)[1]
    il, ir = legacy.flip(k)[0], legacy.flip(m)[1]
    c, s = legacy.WEIGHTS
    bmat, rot = gate.basis, gate.rotation

    def multiply(m, x):
        return m @ (m.conj().T @ x)

    # Apply M to the small basis, then evaluate (c+sD) on the bra.
    u = bmat.reshape(len(a), len(b), -1)
    l = multiply(a, u.reshape(len(a), -1)).reshape(u.shape)
    v = multiply(b, l.transpose(1, 0, 2).reshape(len(b), -1))
    v = v.reshape(len(b), len(a), -1).transpose(1, 0, 2).reshape(bmat.shape)
    span = np.vdot(bmat, v).real
    changed = c * bmat + s * u[il[:, None], ir].reshape(bmat.shape)
    overlap = c + s * np.vdot(a, a[il]).real * np.vdot(b, b[ir]).real
    overlap += np.trace((rot - np.eye(len(rot))) @ (v.conj().T @ changed)).real
    error = np.sqrt(max(0.0, 2 - 2 * overlap))
    return error, np.sqrt(max(0.0, 1 - span))


def measure(n, t, k, halo, ref):
    tick = perf_counter()
    m = k + halo
    marginal = np.kron(*legacy.pair(ref @ ref.conj().T, n, m))
    gate = core.fit(marginal, legacy.channel(marginal, m), halo, 2 * k)
    g, b = gate.rotation, gate.basis
    defect = np.linalg.norm(g.conj().T @ g - np.eye(len(g))) + np.linalg.norm(
        b.conj().T @ b - np.eye(len(g))
    )
    assert defect < 1e-9
    build = perf_counter() - tick
    tick = perf_counter()
    err, outside = active_action(ref, n, k, gate)
    obs = perf_counter() - tick
    return dict(
        r=2 * m,
        fit_s=build,
        observer_s=obs,
        error=err,
        outside=outside,
        residual=gate.residual,
        rank=len(g),
        unitary=defect,
        rss=rss(),
    )


def grid(n, t):
    for k in (2, 3, 4):
        yield k, list(range(5 - k))
    if t in KEY:
        yield 5, [0]


def study(out):
    records = []
    for t in [*KEY, *(x for x in TIMES if x not in KEY)]:
        for n in (5, 7):
            density = rho(n, 0.5, t, True)
            target = root(density)
            legacy.gatecheck(target)
            for k, halos in grid(n, t):
                tick = perf_counter()
                ci, co, loss = legacy.losses(density, n, k)
                opt = optimum(target, n, k)
                if k == 2:
                    common = loss
                geom = perf_counter() - tick
                bound = np.sqrt(max(0.0, -2 * np.expm1(-loss / 2)))
                assert opt <= bound + 2e-7
                for h in halos:
                    row = measure(n, t, k, h, target)
                    assert row["error"] + 2e-7 >= opt
                    records.append(
                        dict(
                            n=n,
                            t=t,
                            w=2 * k,
                            ci=ci,
                            co=co,
                            loss=loss,
                            common=common,
                            bound=bound,
                            optimum=opt,
                            geom_s=geom,
                            **row,
                        )
                    )
                print(n, t, 2 * k, opt, row["error"], rss(), flush=True)
            save(out / "geometry.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    study(args.out)
