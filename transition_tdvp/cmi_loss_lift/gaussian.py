"""A local determinant fit for the zero-onsite-gain fermion pump.

Use independent open-chain caches for gate selection. All chain-wide frames,
entropies, exact split trajectories and CT reference data are observers.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.special import entr

from ..local_lift_comparison.core import geometry
from ..local_lift_comparison.pump import WindowCaches, schedule
from ..local_lift_comparison.pump_channels import _pair
from ..local_lift_comparison.pump_gaussian import signed_error
from .pump_loss import diagnose

OUT = Path(__file__).with_name("results")


@lru_cache(maxsize=64)
def thermal(n, t):
    """Exact open-chain holes from vacuum, for initialization and CT checks."""
    if t == 0:
        return np.eye(n)
    k = 2*np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    k[0, 0] -= 1
    k[-1, -1] -= 1
    e, v = np.linalg.eigh(k)
    return (v * np.exp(-t*np.maximum(e, 0))) @ v.T


def forward(q, j, h):
    r = q.copy()
    ix = slice(j, j+2)
    r[ix] += np.expm1(-h)/2 * r[ix].sum(axis=0)
    r[:, ix] += np.expm1(-h)/2 * r[:, ix].sum(axis=1)[:, None]
    return r


def frame(q):
    c, s = _pair(q)
    return np.vstack((s, c))


def rows(n, s, w):
    return np.r_[s:s+w, n+s:n+s+w]


def rotate(x, s, u):
    i = rows(len(x)//2, s, len(u)//2)
    x[i] = u @ x[i]


def fit(q0, q1, offset, width, ridge=1e-5):
    """Optimize the regularized Slater overlap in a regional canonical frame."""
    if ridge <= 0:
        raise ValueError("positive ridge required")
    x, y = frame(q0), frame(q1)
    i = rows(len(q0), offset, width)
    gram = y.T @ x
    m = x[i] @ np.linalg.solve(gram, y[i].T)
    eye = np.eye(2*width)
    denom = (1+ridge)*eye-m
    if np.linalg.slogdet(gram)[0] <= 0 or np.linalg.slogdet(denom)[0] <= 0:
        raise ArithmeticError("unsupported determinant sign")
    # Transpose polar of (M + ridge I) ((1+ridge) I - M)^(-1).
    a = np.linalg.solve(denom.T, (m + ridge*eye).T)
    # The Accelerate divide-and-conquer SVD returned nonfinite vectors
    # on one nearly degenerate gate in the ridge scan. Use QR iteration.
    u, _, vt = svd(a, full_matrices=False, lapack_driver="gesvd")
    gate = u @ vt
    if not np.all(np.isfinite(gate)) or np.linalg.norm(gate.T@gate-eye) > 1e-9:
        raise ArithmeticError("invalid polar factor")
    return gate


def rotate_frames(q0, q1, offset, width):
    """Baseline local frame-to-frame rotation on the same active window."""
    i = slice(offset, offset+width)
    c0, s0 = _pair(q0[i, i])
    c1, s1 = _pair(q1[i, i])
    a, b = c1@c0+s1@s0, s1@c0-c1@s0
    return np.block([[a, b], [-b, a]])


class Local:
    def __init__(self, n, t0, w, collar=6, pad=8, ridge=1e-5):
        if not (2 <= w <= n and t0 >= 0 and min(collar, pad) >= 0):
            raise ValueError("invalid gate or cache")
        self.n, self.w, self.collar, self.ridge = n, w, collar, ridge
        self.events = schedule(n, 0)
        self.cache = WindowCaches(n, self.events, w, w, collar+pad)
        for _, q in self.cache.regions.values():
            q[:] = thermal(len(q), t0)

    def gate(self, jump, h):
        w = self.w
        s = geometry(self.n, jump.start, 2, w, w)[0]
        lo, q = self.cache.regions[s, w]
        a = max(0, s-lo-self.collar)
        i = slice(a, s-lo+w+self.collar)
        r = q[i, i]
        before = r.copy()
        self.cache.advance(jump, h)
        args = before, r, s-lo-a, w
        return s, fit(*args, self.ridge), rotate_frames(*args)


def entropy(q):
    x = np.linalg.eigvalsh((q+q.T)*.5).clip(0, 1)
    return float((entr(x)+entr(1-x)).sum())


def info(q, r, j, s, w):
    """Direct CAR entropies on exact prefixes. Keep raw cancellation noise."""
    b = np.r_[s:j, j+2:s+w]
    outside = np.r_[:j, j+2:len(q)]
    i = slice(s, s+w)
    a = entropy(q[i, i])-entropy(q)
    return (a-entropy(q[np.ix_(b, b)])+entropy(q[np.ix_(outside, outside)]),
            a-entropy(r[i, i])+entropy(r))


def defects(x, y, s, u, v):
    z = x.copy()
    rotate(z, s, u)
    a = signed_error(z, y)
    z[:] = x
    rotate(z, s, v)
    return dict(local=signed_error(x, y), fit=a, baseline=signed_error(z, y))


def trajectory(n, t0, w, collar=6, pad=8, ridge=1e-5, dt=.125, duration=.5,
               observe=False):
    steps = round(duration/dt)
    if steps < 1 or not np.isclose(steps*dt, duration):
        raise ValueError("expected whole sweeps")
    circuit = Local(n, t0, w, collar, pad, ridge)
    q = thermal(n, t0)
    x0 = frame(q)
    x, z = x0.copy(), x0.copy()
    ends, gates = [], []
    pre = x0
    for k in range(1, steps+1):
        t = t0+k*dt
        for jump, f in circuit.events:
            h = dt*f
            s, u, v = circuit.gate(jump, h)
            rotate(x, s, u)
            rotate(z, s, v)
            r = forward(q, jump.start, h)
            if observe:
                post = frame(r)
                cmi, loss = info(q, r, jump.start, s, w)
                gates.append(dict(gate=len(gates)+1, end=t, start=jump.start,
                                  window=s, h=h, cmi=cmi, loss=loss,
                                  **defects(pre, post, s, u, v)))
                pre = post
            q = r
        ct, split = frame(thermal(n, t)), frame(q)
        ends.append(dict(end=t, motion=signed_error(x0, ct), split_ct=signed_error(split, ct),
                         fit_ct=signed_error(x, ct), baseline_ct=signed_error(z, ct),
                         fit_split=signed_error(x, split), baseline_split=signed_error(z, split),
                         orthogonality=np.linalg.norm(x.T@x-np.eye(n))))
    for row in ends + gates:
        if not np.isfinite(list(row.values())).all():
            raise ArithmeticError("nonfinite observer")
    item = dict(n=n, t0=t0, width=w, collar=collar, pad=pad, ridge=ridge, dt=dt,
                duration=duration, count=steps*len(circuit.events))
    for key in ends[0]:
        if key != "end":
            item['peak_'+key] = max(e[key] for e in ends)
    return item, ends, gates


def isolated(n, t0, j, w, h=.125, collar=6, pad=8):
    circuit = Local(n, t0, w, collar, pad)
    jump = circuit.events[j][0]
    s, u, v = circuit.gate(jump, h)
    q = thermal(n, t0)
    x, y = frame(q), frame(forward(q, j, h))
    b = w-2 if j == 0 else (w-2)//2
    if (max(j-b, 0), min(j+2+b, n)) != (s, s+w):
        raise ValueError("expected a left edge or central window")
    return dict(n=n, t0=t0, start=j, width=w, radius=b, h=h, collar=collar, pad=pad,
                **diagnose(n, t0, j, b, h), **defects(x, y, s, u, v))


def save(name, data):
    OUT.mkdir(exist_ok=True)
    with (OUT / ('gaussian_'+name+'.csv')).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, data[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def run():
    singles = [isolated(128, t0, j, 2+(1 if j == 0 else 2)*b, h)
               for h in (.125, 1.) for t0 in (.125, 1., 4.) for j in (0, 63)
               for b in (2, 4, 8, 12, 16)]
    save("isolated", singles)
    cases = [dict(n=n, t0=t, w=w, observe=(n == 64 and w in (16, 24)))
             for n in (64, 128, 256) for t in (0., .125, 1., 4.) for w in (8, 16, 24)]
    for t in (1., 4.):
        for change in (dict(dt=.0625), dict(pad=14), dict(collar=10),
                       dict(ridge=1e-6), dict(ridge=1e-4)):
            cases.append(dict(n=64, t0=t, w=24, **change))
    summary, ends, gates = [], [], []
    for i, args in enumerate(cases):
        stats, e, g = trajectory(**args)
        print(i, args, stats['peak_fit_ct'], flush=True)
        summary.append(dict(case=i, **stats))
        ends.extend(dict(case=i, **row) for row in e)
        gates.extend(dict(case=i, **row) for row in g)
        if i % 3 == 2 or i == len(cases)-1:
            for name, data in [('runs', summary), ('endpoints', ends), ('gates', gates)]:
                save(name, data)


if __name__ == "__main__":
    run()
