"""Independent checks against unblocked densities, generators and dense CMI."""

import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply
from scipy.sparse import eye, kron
from ...dynamical_markov.model import spin, terms
from ...dynamical_markov.reference import entropy as dense_entropy, root as dense_root
from ...cmi_loss_lift.s120 import reduced
from .direct import apply, entropy, segment, Op, loss, initialize, schedule, start
from .measure import root
from .pauli import Train
from .bound import gain


def initial(n):
    r = np.zeros((2**n,) * 2, complex)
    r[0, 0] = 1.0
    for op in initialize(n, True):
        r = apply(r, op)
    return r


def test_segment():
    n = 5
    r = initial(n)
    for op in schedule(n, 1.4, 0.1, True):
        r = apply(r, op)
    terms_h, jumps = terms(n, 1.4)
    H = sum(c * spin(n, o) for c, o in terms_h)
    I = eye(len(r))
    L = -1j * (kron(H, I) - kron(I, H.T)) + sum(
        c * (kron(spin(n, o), spin(n, o)) - kron(I, I)) for c, o in jumps
    )
    exact = expm_multiply(0.025 * L, r.reshape(-1)).reshape(r.shape)
    assert np.linalg.norm(segment(r, 1.4, 0.025) - exact) < 1e-13


@pytest.mark.parametrize(
    "kind,j,d", [("mix", 0, 2), ("mix", 2, 2), ("xnoise", 1, 1), ("znoise", 4, 1)]
)
def test_cmi(kind, j, d):
    n, w = 5, 4
    r = initial(n)
    for op in schedule(n, 0.5, 0.13, True):
        r = apply(r, op)
    op = Op(kind, j, d, 0.21)
    b = apply(r, op)
    l = start(n, j, d, w)
    W = set(range(l, l + w))
    S = set(range(j, j + d))

    def cmi(a):
        def h(K):
            return dense_entropy(reduced(a, n, K))

        return h(W) + h(set(range(n)) - S) - h(W - S) - dense_entropy(a)

    ds = entropy(b) - entropy(r)
    assert abs(cmi(r) - cmi(b) - loss(r, b, n, op, ds, w)) < 2e-13
    assert np.linalg.norm(root(b) - dense_root(b)) < 1e-12


def test_pauli():
    n = 7
    q = Train(n, 1e-10, 4)
    r = initial(n)
    for h in (0.025, 0.1, 0.05):
        for op in schedule(n, 0.5, h, True):
            q.step(op)
            r = apply(r, op)
            exact = reduced(r, n, [1, 2, 3, 4])
            a = q.window(1, 4)
            a += np.eye(16) * (1 - np.trace(a)) / 16
            assert 4 * np.linalg.norm(exact - a) <= q.error + 1e-11
        q.error *= np.exp(-2 * h)
    assert q.error > 1e-9


def test_tangent():
    a = initial(5)
    op = Op("mix", 2, 2, 0.12)
    b = apply(a, op)
    for f in (0.0001, 0.01, 0.2):
        x = a + f * (b - a)
        e = np.sqrt(32) * np.linalg.norm(x - a)
        c, u, r = gain(a, op, e)
        exact = entropy(apply(x, op)) - entropy(x)
        assert c - u <= exact <= c + u + r


def test_local_rotation():
    """Reconstruct the actual physical conjugations in a changed basis."""
    from ..operators import physical

    n = 5
    theta = 0.37
    phase = np.exp(1j * theta * np.array([bin(k).count("1") for k in range(2**n)]))
    r = np.zeros((2**n, 2**n), complex)
    r[0, 0] = 1.0
    s = r.copy()
    for op in initialize(n, True) + schedule(n, 0.83, 0.025, True):
        mix, k = physical(op, theta=theta)
        h = k if mix else [k]
        full = [np.kron(np.eye(2**op.j), np.kron(x, np.eye(2 ** (n - op.j - op.width)))) for x in h]
        s = sum(x @ s @ x.conj().T for x in full)
        r = apply(r, op)
        assert np.linalg.norm(s - phase[:, None] * r * phase.conj()) < 1e-12
