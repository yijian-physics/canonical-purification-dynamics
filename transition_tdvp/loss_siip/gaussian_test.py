"""Check both the actual projected matrices and noncommuting physical dynamics."""

from functools import reduce
import numpy as np
import pytest
from scipy.linalg import expm

from .gaussian import Adapter, Projection, frame
from .gaussian_study import lift, local_control, pair, supplied
from .integrate import Controls, evolve


def fock(x):
    """Explicit signed many-body square root via occupied minors."""
    a, u = np.linalg.eigh(x)
    n = len(x)
    states = [np.flatnonzero(i & (1 << np.arange(n))) for i in range(2**n)]
    wedge = np.array([[np.linalg.det(u[np.ix_(i, j)]) if len(i) == len(j) else 0.
                       for j in states] for i in states])
    amplitudes = [np.prod(np.where(i & (1 << np.arange(n)), np.sin(a), np.cos(a)))
                  for i in range(2**n)]
    return (wedge*amplitudes) @ wedge.T


def lindblad(rho, jumps):
    out = np.zeros_like(rho)
    for j in jumps:
        d = j.T @ j
        out += j @ rho @ j.T - (d @ rho + rho @ d)/2
    return out


@pytest.mark.parametrize("n", (2, 4))
def test_fock_projection(n):
    rng = np.random.default_rng(n)
    g, r = rng.normal(size=(2, n, n))
    u, _ = np.linalg.qr(rng.normal(size=(n, n)))
    x = (u*np.linspace(.18, 1.49, n)) @ u.T
    create = np.array([[0., 0.], [1., 0.]])
    cs = [reduce(np.kron, [np.eye(2)]*(n-i-1) + [create] +
                 [np.diag([1., -1.])]*i) for i in range(n)]
    jumps = [sum(c*z for c, z in zip(cs, row)) for row in g]
    jumps += [sum(c.T*z for c, z in zip(cs, row)) for row in r]
    root = fock(x)
    source = lindblad(root @ root, jumps)
    op = Projection(x, g.T @ g, r.T @ r)
    h = 1.e-5
    basis = []
    action = []
    for v in np.eye(len(op.b)):
        dx = op.decode(v)
        np.testing.assert_allclose(op.encode(dx), v, atol=2.e-14)
        basis.append((fock(x+h*dx)-fock(x-h*dx))/(2*h))
        action.append(op(v))
    B = np.reshape(basis, (len(op.b), -1))
    scale = np.trace(root @ root @ root)
    np.testing.assert_allclose(B @ B.T, np.eye(len(B)), atol=1.e-9)
    np.testing.assert_allclose(B @ source.ravel()/scale, op.b, atol=1.e-9)
    kb = (root @ np.asarray(basis) + np.asarray(basis) @ root).reshape(B.shape)
    np.testing.assert_allclose(B @ kb.T/scale, np.array(action).T, atol=1.e-9)
    dx = np.linalg.solve(np.array(action).T, op.b) @ B
    np.testing.assert_allclose(root @ dx.reshape(root.shape) + dx.reshape(root.shape) @ root,
                               source, atol=2.e-9)


def test_noncommuting_gain_loss_trajectory():
    n = 6
    rng = np.random.default_rng(211)
    u, _ = np.linalg.qr(rng.normal(size=(n, n)))
    x = np.diag(np.linspace(.15, 1.1, n))
    gain = (u*np.linspace(.08, .7, n)) @ u.T
    loss = np.eye(n)*.3
    model = Adapter(x, gain, loss)
    states, _ = evolve(model, np.linspace(0., 1., 17),
                       Controls(iterations=48, rtol=1.e-10, curvature=1.e-4))
    p = np.diag(np.sin(np.diag(x))**2)
    m = (gain+loss)/2
    for t, theta in states:
        # Independent affine block exponential for the occupation matrix.
        a = expm(t*np.block([[-m, gain], [np.zeros_like(m), m]]))
        ct = (a[:n, :n] @ p + a[:n, n:]) @ a[:n, :n]
        assert lift.signed_error(frame(theta), lift.frame(np.eye(n)-ct)) < 1.e-5


def test_remote_observable_and_sign():
    n = 40
    row = local_control(n, "pair", width=4, duration=.125)
    assert row["first_lower"] > .04 and row["first_loss"] > .13
    x = supplied(n, "pair", 0.).initial()
    np.testing.assert_allclose(frame(x), lift.frame(pair(n)), atol=1.e-12)
    a, u = np.linalg.eigh(x)
    a[0] += np.pi
    assert abs(lift.signed_error(frame(x), frame((u*a) @ u.T))-2.) < 1.e-12
