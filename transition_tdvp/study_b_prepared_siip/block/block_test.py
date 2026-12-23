"""Verify projected identities with dense independent contractions on four spins."""

from time import perf_counter
import numpy as np
import pytest
from .galerkin import Action, Edge, site, gather, basis, emit, adj, inner, cg


@pytest.mark.parametrize("cache", [True, False])
def test_action(cache):
    rng = np.random.default_rng(17)

    def exterior(d):
        q, _ = np.linalg.qr(rng.normal(size=(4, d)))
        p = np.einsum("pa,pij->aij", q, site.P)
        return site.triples([q[None]])[-1], p

    L, A = exterior(3)
    R, B = exterior(4)

    def lift(t):
        return np.einsum("abij,akl,bmn->kimljn", t, A, B).reshape(16, 16)

    def sample():
        t = rng.normal(size=(3, 4, 4, 4)) + 1j * rng.normal(size=(3, 4, 4, 4))
        return t + adj(t)

    x, y, u = sample(), sample(), sample()
    op = Action(L, R, x, cache)
    a, b = lift(x), lift(y)
    expected = inner(lift(u), a @ b + b @ a)
    np.testing.assert_allclose(inner(u, op.apply(y)), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inner(u, op.apply(y)), inner(op.apply(u), y), atol=1e-12)


def test_diagonal():
    v = np.diag([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, 4, 4)
    op = Action(site.UNIT, site.UNIT, v)
    b = np.arange(16, dtype=complex).reshape(1, 1, 4, 4)
    b = b + adj(b)
    np.testing.assert_allclose(op.apply(op.jacobi() * b), b)
    x, info = cg(op, b, True, perf_counter() + 3, 20)
    np.testing.assert_allclose(op.apply(x), b)
    assert info["iterations"] == 1


def test_edges():
    q = [np.eye(4).reshape(1, 4, 4), np.eye(4).reshape(4, 4, 1)]
    e = Edge()
    assert e.get(q)[1] == 0
    assert e.get(q)[1] == 2
    q[1] *= -1
    a, hits = e.get(q)
    assert hits == 1
    np.testing.assert_allclose(a, site.triples(q)[-1])
    q[0] = q[0][:, :, :2]
    q[1] = q[1][:2]
    b, hits = e.get(q)
    assert hits == 0
    np.testing.assert_allclose(b, site.triples(q)[-1])


def test_roundtrip():
    rng = np.random.default_rng(23)
    a = [rng.normal(size=(2, 4, 3)), rng.normal(size=(3, 4, 5))]
    P = basis(2)
    z = gather(a, P)
    np.testing.assert_allclose(z, adj(z))
    b, cut, work = emit(z, P, 2)
    assert cut < 1e-12
    np.testing.assert_allclose(gather(b, P), z / np.linalg.norm(z), atol=1e-12)
