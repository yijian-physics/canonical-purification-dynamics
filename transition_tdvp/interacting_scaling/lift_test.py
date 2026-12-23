"""Short, model-independent dense checks for the lift and its observer."""

import numpy as np
from numpy.linalg import norm
from numpy.testing import assert_allclose

from ..adaptive_spatial_siip.crossing_reference import matrix
from ..dynamical_markov.reference import root
from .cert import score
from .physical.pauli import PAULI
from .pilot import Paired, old
from .policy import Local, polar, split


def test_complex_kraus_on_vacuum():
    rng = np.random.default_rng(32)
    z = rng.normal(size=(16, 4)) + 1j * rng.normal(size=(16, 4))
    kraus = np.linalg.qr(z)[0].reshape(4, 4, 4)
    lift = Local(5, width=3, reg=1e-12, cut=1e-10)
    lift.channel(1, 2, kraus)
    vectors = kraus[:, :, 0]
    expected = root(vectors.T @ vectors.conj())
    expected = np.kron(np.diag([1, 0]), np.kron(expected, np.diag([1, 0, 0, 0])))
    y = matrix(lift.y.tensors)
    assert norm(y - expected) < 1e-10
    assert norm(y - y.conj().T) < 1e-12
    assert lift.history[-1]["defect"] < 1e-12


def test_compact_polar_and_complex_extension():
    rng = np.random.default_rng(123)
    a, b = rng.normal(size=(2, 64, 5))
    g = polar(a, b, 1e-5)
    ident = np.eye(64)
    rotation = g.act(ident[None])[0]
    assert np.isrealobj(rotation)
    assert_allclose(rotation.T @ rotation, ident, atol=2e-13)
    # Check the compact fit against the full regularized Procrustes problem.
    u, _, vh = np.linalg.svd(b @ a.T + 1e-5 * ident)
    assert norm(rotation @ a - u @ vh @ a) < 1e-10
    paired = Paired(g, 3)
    x = rng.normal(size=(2, 64, 3)) + 1j * rng.normal(size=(2, 64, 3))
    y = paired.act(x)
    assert_allclose(paired.act(1j * x), 1j * y, atol=2e-13)
    assert_allclose(norm(y), norm(x), rtol=2e-13)


def test_normalized_tt_displacement():
    rng = np.random.default_rng(78)
    x = rng.normal(size=(1, 4**4, 1))
    x /= norm(x)
    a = old.tn.vacuum(4)
    lost, _, length = split(a, 0, 4, x, old.Policy(cap=2, cut=1e-12))
    assert lost > 0.1 and a.bond_dimension() == 2
    y = old.block(a, 0, 4)
    assert_allclose(norm(y), 1, atol=1e-13, rtol=0)
    assert_allclose(length**2 + lost, 1, atol=1e-13, rtol=0)
    assert_allclose(norm(x - y), np.hypot(np.sqrt(lost), 1 - length), atol=1e-13, rtol=0)


def test_feedback_transport_and_expiry():
    lift = Local(7, width=3)
    residual = np.arange(64.0).reshape(1, 64, 1)
    lift.memory = (1, 3, residual, 4)
    assert lift.incoming(1, 3)[1] == 5
    translated, age = lift.incoming(2, 3)
    # The vacuum projects the departed site onto |00> and appends |00>.
    expected = np.zeros((16, 4))
    expected[:, 0] = residual.ravel()[:16]
    assert_allclose(translated.reshape(16, 4), expected)
    assert age == 5
    for j, w in [(0, 3), (3, 3), (1, 2)]:
        assert lift.incoming(j, w) == (None, 0)
    lift.memory = (1, 3, residual, 5)
    assert lift.incoming(1, 3) == (None, 0)
    lift.memory = (1, 3, residual, 0)
    lift.coherent(2, 1, PAULI[2])
    assert lift.memory is None


def test_score_encloses_dense_noncommuting_error():
    identity, x, y, z = PAULI
    # Two product terms with Hermitian cores, including a purely imaginary one.
    left = np.stack((identity + 0.12 * x, 0.02 * z), axis=-1).reshape(1, 4, 2)
    right = np.stack((identity - 0.09 * z, y)).reshape(2, 4, 1)
    candidate = np.kron(identity + 0.12 * x, identity - 0.09 * z) + 0.02 * np.kron(z, y)
    cores = [left / norm(candidate), right]
    candidate /= norm(candidate)
    delta = 0.00032 * np.kron(y, x)
    rho = candidate @ candidate + delta
    assert norm(rho @ candidate - candidate @ rho) > 1e-5
    # Independent Pauli expectation coordinates for the reference density.
    coeff = np.array([[np.trace(np.kron(a, b) @ rho).real for b in PAULI] for a in PAULI])
    ref = [np.eye(4)[None], coeff[:, :, None]]
    result = score.evaluate(cores, [(ref, 0.0)], 0.0, variant=[[1, 1]])
    assert 0 < result["gap"] < 1
    weight = np.kron(*score.product(cores))
    distance = np.sqrt(4 * norm(weight @ delta) ** 2 + 1e-12)
    assert_allclose(result["dist"][0], distance, rtol=2e-8)
    actual = norm(candidate - root(rho))
    assert 1e-5 < actual <= result["upper"][0] < 0.01
