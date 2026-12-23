"""Fock-space S-II-P contractions for real gauge-invariant Gaussian roots.

Theta is a signed root chart. Occupied and empty amplitudes are sin(theta)
and cos(theta). The frame is orthonormal in the many-body Frobenius metric.
No covariance, propagator, local fit, or exact solution enters the force.
"""

import numpy as np
from ..general_offcritical.solver import solve


def sym(x):
    return (x + x.T) * 0.5


def frame(x):
    """Oriented doubled Slater frame, including signs of the root."""
    a, u = np.linalg.eigh(x)
    return np.vstack(((u*np.sin(a)) @ u.T, (u*np.cos(a)) @ u.T))


class Projection:
    """B*{X,B.} and B*L(X²), each divided by tr(X³) for dynamic range."""

    def __init__(self, x, gain, loss):
        a, u = np.linalg.eigh(x)
        n = len(x)
        s, c = np.sin(a), np.cos(a)
        p, q = s*s, c*c
        t = c*q+s*p
        if np.min(t) < 1e-8:
            raise ArithmeticError("outside the regular root chart")
        g, r = u.T @ gain @ u, u.T @ loss @ u
        j = np.diag(g)*q - np.diag(r)*p
        # Diagonal occupation variations give a diagonal plus rank-one block.
        z = (s-c)/t
        self.h = s*c*z
        self.d = 2*(s*c*(s+c)/t - self.h**2)
        b = (s+c)*j/t + self.h*((z @ j) - z*j)
        # Coherences exchange i and k, leaving spectator modes unchanged.
        i, k = np.triu_indices(n, 1)
        self.w = (s[i]*c[k] + c[i]*s[k])/(t[i]*t[k])
        y = (g[i, k]*(q[i]+q[k]) - r[i, k]*(p[i]+p[k])) / (
            np.sqrt(2.)*t[i]*t[k])
        self.b = np.r_[b, y]
        self.u, self.i, self.k = u, i, k
        self.factor = np.sqrt(2.) * np.sinc((a[i]-a[k])/np.pi)

    def __call__(self, v):
        n = len(self.h)
        y = self.d*v[:n] + 2*self.h*(self.h @ v[:n])
        return np.concatenate((y, self.w*v[n:]))

    def encode(self, dx):
        a = self.u.T @ dx @ self.u
        return np.r_[np.diag(a), self.factor*a[self.i, self.k]]

    def decode(self, v):
        n = len(self.h)
        a = np.diag(v[:n])
        a[self.i, self.k] = a[self.k, self.i] = v[n:]/self.factor
        return sym(self.u @ a @ self.u.T)


class Adapter:
    """Real linear gain and loss jumps with arbitrary positive Gram matrices."""

    def __init__(self, x, gain, loss=None):
        self.n = len(x)
        if loss is None:
            loss = np.zeros_like(x)
        for a in (x, gain, loss):
            if (a.shape != (self.n, self.n) or np.iscomplexobj(a)
                    or not np.isfinite(a).all() or not np.allclose(a, a.T)):
                raise ValueError("expected real symmetric finite matrices")
        if min(np.min(np.linalg.eigvalsh(a)) for a in (gain, loss)) < -1e-11:
            raise ValueError("invalid jump Gram")
        self.x, self.gain, self.loss = x, gain, loss

    def initial(self):
        return self.x.copy()

    @staticmethod
    def bond(x):
        return 0  # Not a TT. Report the chart dimension separately.

    @staticmethod
    def add(x, y, c=1.):
        return x + c*y

    @staticmethod
    def scale(x, c):
        return x*c

    @staticmethod
    def distance(x, y):
        # Chart Frobenius distance bounds path length along the affine segment.
        return float(np.linalg.norm(x-y))

    @staticmethod
    def retract(x, cap):
        return sym(x), 0.

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        op = Projection(x, self.gain, self.loss)
        seed = None if prior is None else op.encode(prior)
        v, info = solve(op, op.b, initial=seed, config=solver_cfg)
        info.update(dimension=len(v), force_bond=0, force_cut_norm=0.)
        return op.decode(v), info
