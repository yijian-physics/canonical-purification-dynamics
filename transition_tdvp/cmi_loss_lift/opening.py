"""Polarized S120 near the origin. Exact finite-spin tests and tangent data.

The step doubles a clock from t to 2t. The tangent data take t to zero at
fixed N. The exact finite-time data always use the full spin Hilbert space.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import xlogy

from ..local_lift_comparison import core, spin
from .s120 import entropy, fit_gate, reduced, root_entropy, unfold

OUT = Path(__file__).with_name("results")


def coefficients(n, terms, clocks):
    """Tridiagonal single-excitation block in the polarized basis."""
    d = np.zeros(n)
    e = np.zeros(n-1)
    for (j, support, rate), h in zip(terms, clocks):
        d[j:j+support] += h*rate
        if support == 2:
            e[j] += h*rate
    return d, e


def root_and_trace(d, e):
    vals, vecs = eigh_tridiagonal(d, e)
    if vals.min() < 0:
        raise ArithmeticError("invalid excitation block")
    return (vecs*np.sqrt(vals))@vecs.T, xlogy(vals, vals).sum()


def restricted(data, l, w):
    d, e = data
    return root_and_trace(d[l:l+w], e[l:l+w-1])


def increment(pre, post, l, w):
    a, f = restricted(pre, l, w)
    b, g = restricted(post, l, w)
    return b-a, g-f


def tangent(n, b):
    """Leading coefficients of I/t, loss/t, motion/sqrt(t), defect/sqrt(t)."""
    w, j = 2*b+2, n//2-1
    l = j-b
    if n % 2 or not 1 <= b or w >= n:
        raise ValueError("need a central bond with a nonempty buffer and exterior")
    terms = spin.terms(n, 0.)
    clocks = np.ones(len(terms))
    pre = coefficients(n, terms, clocks)
    clocks[j] += 1
    post = coefficients(n, terms, clocks)
    delta, full_df = increment(pre, post, 0, n)
    local, window_df = increment(pre, post, l, w)
    # The two intervals left after removing the support give identical traces.
    cmi = (xlogy_spectrum(n) - 2*xlogy_spectrum(j) -
           xlogy_spectrum(w) + 2*xlogy_spectrum(b))
    motion = np.linalg.norm(delta)
    delta[l:l+w, l:l+w] -= local
    loss = window_df-full_df
    defect = np.linalg.norm(delta)
    return dict(n=n, b=b, width=w, cmi=cmi, loss=loss, fraction=loss/cmi,
                motion=motion, defect=defect, relative=defect/motion)


def xlogy_spectrum(m):
    vals = 4*np.sin(np.pi*np.arange(1, m+1)/(2*m+2))**2
    return xlogy(vals, vals).sum()


def rotate(x, n, l, delta):
    """Oriented real plane rotation on the doubled active spins, in X basis."""
    w = len(delta)
    theta = np.linalg.norm(delta)
    if theta == 0:
        return x.copy()
    vacuum = np.full(2**w, 2.**(-w/2))
    indices = np.arange(2**w)[None, :]
    flips = (1-2*((indices >> np.arange(w-1, -1, -1)[:, None]) & 1))*vacuum
    direction = flips.T @ (delta/theta) @ flips
    a = unfold(np.outer(vacuum, vacuum), w, 0, w)[:, 0]
    b = unfold(direction, w, 0, w)[:, 0]
    z = unfold(x, n, l, w)
    av, bv = a@z, b@z
    c, s = np.cos(theta)-1, np.sin(theta)
    change = np.outer(a, c*av-s*bv) + np.outer(b, s*av+c*bv)
    return fold(z+change, n, l, w)


def fold(z, n, l, w):
    """Restore external rows in the same order as unfold()."""
    u = z.reshape(4**w, 4**l, -1).transpose(1, 0, 2)
    axes = tuple(range(0, 2*n, 2)) + tuple(range(1, 2*n, 2))
    return u.reshape((2,)*(2*n)).transpose(axes).reshape(2**n, 2**n)


def information(rho, hx, sigma, hy, n, l, w, j, size):
    window = list(range(l, l+w))
    rest = sorted(set(range(n)) - set(range(j, j+size)))
    buf = sorted(set(window) & set(rest))
    a = entropy(reduced(rho, n, window))-hx
    cmi = a-entropy(reduced(rho, n, buf))+entropy(reduced(rho, n, rest))
    loss = a-entropy(reduced(sigma, n, window))+hy
    return cmi, loss


def exact(n, t, w, sweep=False, log=None):
    """Full density matrices and actual rotations. Start at the exact root."""
    j0 = n//2-1
    terms = spin.terms(n, 0.)
    clocks = np.ones(len(terms))
    def state():
        return spin.scheduled_marginal(0, n, terms, clocks*t)
    rho = state()
    x0, hx = root_entropy(rho)
    x, xp = x0.copy(), x0.copy()
    incoming = x0
    r = min(n-1, w+2)
    for k in (range(len(terms)) if sweep else [j0]):
        j, size, _ = terms[k]
        l, _, m, _ = core.geometry(n, j, size, w, r)
        p = spin.scheduled_marginal(m, r, terms, clocks*t)
        gate = fit_gate(p, l, w, m, r, terms[k], t, "procrustes")
        xp = fold(gate.act(unfold(xp, n, l, w)[None])[0], n, l, w)
        pre = coefficients(n, terms, clocks)
        clocks[k] += 1
        post = coefficients(n, terms, clocks)
        delta = increment(pre, post, l, w)[0]
        x = rotate(x, n, l, np.sqrt(t)*delta)
        if log is not None:
            sigma = state()
            y, hy = root_entropy(sigma)
            cmi, loss = information(rho, hx, sigma, hy, n, l, w, j, size)
            z = gate.act(unfold(incoming, n, l, w)[None])[0]
            log.append(dict(n=n, t=t, width=w, fit_width=r, gate=k+1,
                            start=j, size=size, left=l, cmi=cmi, loss=loss,
                            motion=np.linalg.norm(y-incoming),
                            defect=np.linalg.norm(z-unfold(y, n, l, w)),
                            error=np.linalg.norm(xp-y)))
            incoming, rho, hx = y, sigma, hy
    if max(abs(np.linalg.norm(z)-1) for z in (x, xp)) > 2e-10:
        raise ArithmeticError("lost normalization")
    sigma = state()
    y, hy = root_entropy(sigma)
    motion, defect = np.linalg.norm(x0-y), np.linalg.norm(x-y)
    item = dict(n=n, t=t, width=w, gates=len(terms) if sweep else 1,
                motion=motion, defect=defect, relative=defect/motion,
                fit_width=r, fitted=np.linalg.norm(xp-y), fit_relative=np.linalg.norm(xp-y)/motion)
    if not sweep:
        if log is not None:
            raise ValueError("gate log is for connected sweeps")
        cmi, loss = information(rho, hx, sigma, hy, n, l, w, j0, 2)
        item.update(cmi=cmi, loss=loss, fraction=loss/cmi)
    return item


def run():
    OUT.mkdir(exist_ok=True)
    data = [tangent(6*b+2, b) for b in (1, 2, 4, 8, 16, 32, 64, 128)]
    data += [tangent(n, b) for n, b in ((8, 2), (10, 1), (10, 2))]
    gates = []
    for name in ("tangent", "bond", "sweep", "gates"):
        if name == "gates":
            data = gates
        elif name != "tangent":
            data = [exact(n, t, w, sweep=name == "sweep",
                          log=gates if name == "sweep" and n == 10 and t in (.01, .125) else None)
                    for n in (8, 10) for t in (1e-6, 1e-4, .001, .01, .125)
                    for w in (4, 6)]
        with (OUT / ("opening_"+name+".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, data[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    run()
