"""Projected physical forces on random MPO bases, including nonclosed actions."""

import numpy as np
import pytest

from ..compact_siip import site
from .model import X, Z, spin, terms
from .spatial_reference import chain_distance, prefix_root
from .spatial_residual import relative_residual
from .test_spatial_reference import _dense


def dense(y):
    return _dense(site.physical(y))


def test_project_before_solve_nonclosed_jump():
    # Compare the exact projected source even when no site can represent
    # the action of the jump on its entire test space.
    rng = np.random.default_rng(426)
    a = [rng.normal(size=(l, 4, r)) for l, r in [(1, 2), (2, 3), (3, 2), (2, 1)]]
    a[0] /= site.norm(a)
    op = {0: X, 1: Z, 3: X}
    q, G, _ = site.canonical(a)
    r, F, _ = site.canonical(site.flip(a))
    l = site.triples(q)
    s = site.triples(r)
    d, w = site.assign(q, r, [], [(1.0, op)])
    assert w > 0.1 and len(d) == 1
    ((i, g),) = d.items()
    j = len(a) - 1 - i
    x = site.to_center(a[i], G[i], F[j])
    root = dense(a)
    rho = root @ root
    U = spin(len(a), op).toarray()
    rhs = U @ rho @ U.conj().T - rho
    columns = [dense(q[:i] + [e.reshape(x.shape)] + site.flip(r[:j])) for e in np.eye(x.size)]

    def encode(m):
        return np.array([np.vdot(c, m).real for c in columns])

    metric = site.metric(l[i], s[j], x)
    ref = np.stack([encode(root @ c + c @ root) for c in columns])
    assert np.max(abs(2 * metric - ref)) < 2.0e-13
    b = g.mat @ (metric @ x.ravel())
    assert len(g.extra) == 1
    for A, P, B in site.correction(g, q, r, l, s, i):
        b += site.metric(A, B, x, P) @ x.ravel()
    assert np.max(abs(b - encode(rhs))) < 2.0e-13


def test_guard_and_allocation():
    with pytest.raises(ValueError):
        site.opening([[1, 0]] * 5, [(1.0, {0: X, 4: X})], [], 0.001)
    with pytest.raises(ValueError):
        site.channel([np.ones((1, 4, 1))], {0: np.diag([1, 0])}, 1.0)
    H, L = terms(5, 0.0)
    with pytest.raises(ValueError):
        site.opening([[1, 0]] * 5, H, L, 0.0)


@pytest.mark.parametrize("n", [17, 33, 65])
def test_large_spatial_step_and_projected_channel(n):
    H, L = terms(n, 0.0)
    y = site.opening([[1.0, 0.0]] * n, H, L, 0.001)
    assert max(a.shape[-1] for a in y) <= 12
    stats = []
    v = site.field(y, H, L, stats)
    assert relative_residual(y, v, H, L) < 1.0e-9
    a = site.step(y, 0.0004, H, L, stats)
    assert chain_distance(site.physical(a), prefix_root(n, 0.0014)) < 1e-5
    i, hist, _, _ = site.channel(a, {0: X, 2: X}, 0.008)
    assert len(hist) > 1
    for u, b in hist:
        a[i] = b
        assert chain_distance(site.physical(a), prefix_root(n, 0.0014, 0, u)) < 0.001
