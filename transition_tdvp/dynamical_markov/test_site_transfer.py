"""Held-out physical trajectories for the spatial solver. No symmetry sectors."""

from functools import reduce

import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from ..compact_siip.site import channel, opening, physical, step

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def _dense(y):
    # Contract the physical MPO and regroup adjacent row/column indices.
    a = reduce(lambda a, b: np.tensordot(a, b, axes=(-1, 0)), physical(y))
    n = len(y)
    axes = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
    return a.reshape([2] * (2 * n)).transpose(axes).reshape(2**n, 2**n)


def _root(rho):
    values, basis = np.linalg.eigh((rho + rho.conj().T) / 2)
    assert min(values) > -1e-12 and abs(np.trace(rho) - 1) < 1e-12
    return (basis * np.sqrt(np.maximum(values, 0))) @ basis.conj().T


def _word(n, op):
    return reduce(np.kron, (op.get(i, I) for i in range(n)))


def _generator(n, H, L):
    """Dense physical Lindblad generator in column-major vectorization."""
    a = np.zeros((2**n, 2**n), complex)
    for c, op in H:
        a -= 1j * c * _word(n, op)
    jumps = [np.sqrt(g) * _word(n, op) for g, op in L]
    for j in jumps:
        a -= 0.5 * (j.conj().T @ j)
    m = np.kron(np.eye(len(a)), a) + np.kron(a.conj(), np.eye(len(a)))
    return m + sum(np.kron(j.conj(), j) for j in jumps)


def _path(m, rho, h, count):
    refs = expm_multiply(m, rho.ravel(order="F"), start=0, stop=h * count, num=count + 1)
    return [r.reshape(rho.shape, order="F") for r in refs[1:]]


def test_driven_mixed_sites_and_general_unitary_jump():
    # Noncommuting, site-dependent drives, loss, gain and dephasing.
    states = [(I + 0.38 * Y - 0.24 * X) / 2, (I - 0.54 * Z) / 2, (I + 0.29 * X + 0.41 * Z) / 2]
    H = [(0.47, {0: Z}), (-0.38, {1: Y}), (0.22, {2: X + 0.6 * Y})]
    decay = (X + 1j * Y) / 2
    L = [(0.6, {0: decay}), (0.18, {1: decay.T}), (0.23, {2: Y}), (0.16, {1: X})]
    y = []
    for rho in states:
        root = _root(rho)
        coords = [np.trace(p @ root).real / np.sqrt(2) for p in (I, X, Y, Z)]
        y.append(np.array(coords).reshape(1, 4, 1))

    h = 0.02
    refs = _path(_generator(3, H, L), reduce(np.kron, states), h, 5)
    stats = []
    for rho in refs:
        y = step(y, h, H, L, stats)
        assert np.linalg.norm(_dense(y) - _root(rho)) < 1.0e-8
    assert len(stats) == 4 * len(refs)

    # This unitary does not square to I. Compare to the physical exponential.
    op = {1: expm(-1j * (0.39 * X - 0.31 * Y + 0.52 * Z))}
    gen = _generator(3, [], [(1.0, op)])
    i, traj, leak, residual = channel(y, op, 0.27, ceiling=0.03)
    assert i == 1 and traj[-1][0] == 0.27 and leak < 1e-7 and residual < 1e-10
    for u, b in traj:
        ref = expm_multiply(u * gen, refs[-1].ravel(order="F")).reshape(8, 8, order="F")
        assert np.linalg.norm(_dense(y[:i] + [b] + y[i + 1 :]) - _root(ref)) < 1e-8


def test_rotated_inhomogeneous_chain_and_overlapping_channels():
    """Complex local axes, unequal couplings and rates, no reference restarts."""
    rotations = [
        expm(-1j * ((0.11 + 0.04 * j) * X + (0.49 - 0.07 * j) * Y - (0.32 + 0.09 * j) * Z))
        for j in range(5)
    ]
    vectors = [u[:, 0] for u in rotations]
    axes = [u @ X @ u.conj().T for u in rotations]
    edges = [{j: axes[j], j + 1: axes[j + 1]} for j in range(4)]
    H = list(zip([0.79, -0.61, 0.89, 1.14], edges))
    for j, weight in [(1, 0.47), (3, -0.73)]:
        u = rotations[j]
        H.append((weight, {j: u @ Z @ u.conj().T}))
    L = list(zip([0.12, 0.18, 0.27, 0.19], edges))

    v = reduce(np.kron, vectors)
    h = 0.002
    refs = _path(_generator(5, H, L), np.outer(v, v.conj()), h, 8)
    y = opening(vectors, H, L, h)
    coarse = opening(vectors, H, L, 2 * h)
    early_error = np.linalg.norm(_dense(y) - _root(refs[0]))
    assert early_error < np.linalg.norm(_dense(coarse) - _root(refs[1])) < 1.0e-4
    stats = []
    for rho in refs[1:]:
        y = step(y, h, H, L, stats)
        assert np.linalg.norm(_dense(y) - _root(rho)) < 1.0e-4
    assert len(stats) == 4 * (len(refs) - 1)

    rho = refs[-1]
    for start in [0, 2]:
        op = {j: axes[j] for j in (start, start + 2)}
        w = _word(5, op)
        i, traj, leak, residual = channel(y, op, 0.24)
        assert traj[-1][0] == 0.24 and leak < 1e-6 and residual < 1e-7
        for u, b in traj:
            p = -np.expm1(-2 * u) / 2
            target = (1 - p) * rho + p * (w @ rho @ w.conj().T)
            y[i] = b
            assert np.linalg.norm(_dense(y) - _root(target)) < 1.0e-4
        rho = target


def test_correlated_mixed_pair():
    """Full-rank entangled input with complex, nonunitary two-site jumps."""
    bell = np.array([1, 0, 0, 1j]) / np.sqrt(2)
    rho = 0.6 * np.outer(bell, bell.conj()) + 0.1 * np.eye(4)
    root = _root(rho)
    pauli = [I, X, Y, Z]
    coeffs = np.array([[np.trace(root @ np.kron(a, b)).real / 2 for b in pauli] for a in pauli])
    u, s, vh = np.linalg.svd(coeffs)
    y = [u.reshape(1, 4, 4), (s[:, None] * vh).reshape(4, 4, 1)]
    assert np.linalg.norm(_dense(y) - root) < 1e-12
    H = [(0.22, {0: X, 1: Z}), (0.4, {1: X}), (-0.38, {0: Y, 1: Y})]
    L = [(0.31, {0: (X + 1j * Y) / 2, 1: Z + 0.2j * X}), (0.48, {0: Y, 1: (Z + I) / 2})]
    stats = []
    # Both sites can carry any term. Tied projections should be assigned
    # consistently throughout RK4 despite floating-point gauge changes.
    h = 0.01
    for ref in _path(_generator(2, H, L), rho, h, 6):
        y = step(y, h, H, L, stats)
        assert np.linalg.norm(_dense(y) - _root(ref)) < 1.0e-8
    assert max(s[1] for s in stats) < 1.0e-10
