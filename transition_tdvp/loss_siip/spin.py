"""S120 data and observers for small finite-chain S-II-P benchmarks.

The production force, tangent space and root retraction are inherited from
compact_siip.  Dense data enter only for supplied positive-time starts and scoring.
"""
from functools import lru_cache

import numpy as np
from factor_tdvp.tangent_solver import matrix, tn

from ..cmi_loss_lift import s120
from ..compact_siip.spin import Adapter as Physical
from ..projected import _COORDS, _transform
from ..pump_scaling.kernels import round_root


def cases():
    """Tuples (length, preparation, supplied time, endpoint) for small loss."""
    return [(n, prep, 0., 1.) for n in (8, 10) for prep in ("biased", "fair")] + [
        (10, "polarized", 0.01, 0.02)
    ]


def checkpoints(t0, T):
    return [float(t0)] + [float(t) for t in np.arange(.125, T, .125) if t > t0] + [float(T)]


def pair_initial(n):
    """Z-basis correlated ends with uniform interior, represented in the X basis."""
    if n < 3:
        raise ValueError("expected separated endpoints")
    flip = np.array([[0., 1.], [1., 0.]])
    pair = np.kron(np.kron(flip, np.eye(2**(n - 2))), flip)
    return (np.eye(2**n) + .8 * pair) / 2**n


@lru_cache(maxsize=32)
def reference(n, prep, t):
    """Independent full physical Schur channel and principal root."""
    jumps = s120.spin.terms(n, 0.)
    times = np.full(len(jumps), t)
    if prep == "pair":
        rho = pair_initial(n) * s120.spin.scheduled_marginal(0, n, jumps, times) * 2**n
    else:
        rho = s120.marginal(n, prep, jumps, times, 0, n)
    x = s120.root_entropy(rho)[0]
    x.setflags(write=False)
    return x


def prepared(n, prep):
    """Ordinary TT of the principal root, built from commuting physical factors."""
    identity = np.eye(2)
    flip = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])

    def term(operators):
        train = tn.MPS(n, max_bond=2)
        train.center = n - 1
        train.tensors = []
        angle = .5 * np.arcsin(.25)
        for j, p in enumerate(operators):
            a, b = p.ravel() / np.sqrt(2.), (p @ flip).ravel() / np.sqrt(2.)
            if prep == "pair":
                core = a[None, :, None]
            elif j % 2 == 0:
                core = np.stack([np.cos(angle)*a, np.sin(angle)*b], axis=1)[None]
            else:
                core = np.stack([a, b])[:, :, None]
            train.tensors.append(core)
        return train

    if prep == "pair" and n >= 3:
        c, string = .8, [flip] + [identity]*(n-2) + [flip]
    elif prep in ("fair", "biased") and n % 2 == 0:
        c, string = (.5 if prep == "biased" else 0.), [z]*n
    else:
        raise ValueError("expected a dimer chain or separated pair")
    theta = .5 * np.arcsin(c)
    x = term([identity]*n)
    if c:
        x = tn.add(x, term(string), alpha=np.cos(theta), beta=np.sin(theta))
    return x


def supplied(x, n, cap):
    """TT-SVD of supplied input, retaining a real Pauli gauge at a rank cut."""
    coefficients = tn.to_interleaved(x, n).reshape((4,) * n)
    for _ in range(n):
        coefficients = np.tensordot(coefficients, _COORDS.conj(), axes=(0, 1))
    if np.linalg.norm(coefficients.imag) > 1e-11:
        raise ValueError("expected a Hermitian input")
    tt = tn.from_dense(coefficients.real, n, cap)
    tt.tensors[-1] /= np.linalg.norm(tt.tensors[-1])
    return _transform(tt, _COORDS.T)


class Adapter(Physical):
    """Unconditioned physical generator at gamma=0. No preparation register."""
    lawson = False

    def __init__(self, n=8, prep="biased", start_time=0., cap=6,
                 root_cut=1.5e-4, window=6):
        super().__init__(n=n, gamma=0., root_cut=root_cut, window=window)
        if prep not in ("biased", "fair", "polarized", "pair") or cap < 1:
            raise ValueError("invalid preparation or initial cap")
        self.prep, self.start_time, self.cap = prep, start_time, cap

    def initial(self):
        if self.start_time == 0:
            if self.prep == "polarized":
                return super().initial()
            return round_root(prepared(self.n, self.prep), self.cap)[0]
        return supplied(reference(self.n, self.prep, self.start_time), self.n, self.cap)

    def open(self, t, cap, work):
        if self.prep != "polarized" or self.start_time:
            raise ValueError("the physical opening requires a polarized quench")
        return super().open(t, cap, work)

    def error(self, x, t):
        """Signed root distance, with no overlap alignment or absolute value."""
        return float(np.linalg.norm(matrix(x) - reference(self.n, self.prep, t)))
